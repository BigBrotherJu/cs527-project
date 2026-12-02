"""Time flashinfer.prefill.trtllm_fmha_v2_prefill (FP8 query and paged FP8 KV
cache, bf16 output) alone on a fixed set of shapes.

Which shapes:

    python /task/bench_task.py                     # every shape in
                                                   # /task/shapes.json
    python /task/bench_task.py --shape NAME        # only shape NAME of
                                                   # /task/shapes.json
    python /task/bench_task.py --shapes FILE       # every shape in FILE
    python /task/bench_task.py --shapes FILE --shape NAME
                                                   # only shape NAME of FILE

FILE has the format of /task/shapes.json. Any of these also takes:

    --check         compare each shape's result with a torch reference too,
                    before and after the timed calls
    --json OUT      write the results to OUT as JSON too
    --repeat-ms N   time each shape for N milliseconds

Only the prefill call is timed; its inputs (quantized query, paged KV cache,
page table, lengths, workspace, output) are built once per shape. Timing uses
CUDA events with a cold L2 before every iteration, and the median per shape is
reported. CUDA events rather than CUPTI, because the image has no cupti-python
and every arm of a comparison must use the same timer. Results also report
TFLOPS: 4 * heads * head_dim * (number of unmasked query-key pairs).
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch


def _patch_cutlass_dsl_operand_major_mode():
    """The image's nvidia-cutlass-dsl (that of the commit's CI image) is older
    than the repository needs: `import flashinfer` reads
    cute.nvgpu.OperandMajorMode, which this version has only as
    cute.nvgpu.tcgen05.OperandMajorMode. The upstream tests/conftest.py
    patches it the same way before importing flashinfer."""
    try:
        import cutlass.cute as cute
        from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
    except ImportError:
        return
    if not hasattr(cute.nvgpu, "OperandMajorMode"):
        cute.nvgpu.OperandMajorMode = OperandMajorMode


_patch_cutlass_dsl_operand_major_mode()

from flashinfer.prefill import trtllm_fmha_v2_prefill  # noqa: E402
from flashinfer.testing import bench_gpu_time  # noqa: E402

LAYOUT = "Q_PAGED_KV_HND"
FP8 = torch.float8_e4m3fn
WORKSPACE_BYTES = 128 * 1024 * 1024


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def to_fp8(x):
    """Per-tensor FP8 quantization: (x_fp8, scale) with x ~= x_fp8 * scale."""
    amax = x.abs().max().float().clamp(min=1e-12)
    scale = amax / torch.finfo(FP8).max
    return (x / scale).clamp(-448, 448).to(FP8), scale.item()


def make_inputs(cfg, seed=0):
    """Random inputs for one shape. Returns (kwargs, q_scale, kv_scale):
    kwargs are trtllm_fmha_v2_prefill's arguments, the scales dequantize the
    query and the KV cache for the reference."""
    torch.manual_seed(seed)
    b, s = cfg["batch"], cfg["seq"]
    hq, hkv, d, page = (cfg["num_qo_heads"], cfg["num_kv_heads"],
                        cfg["head_dim"], cfg["page_size"])

    # Every sequence has s query and s KV tokens; its pages are contiguous.
    pages_per_seq = (s + page - 1) // page
    seq_lens = torch.full((b,), s, dtype=torch.int32, device="cuda")
    cum = torch.arange(b + 1, dtype=torch.int32, device="cuda") * s
    block_tables = torch.arange(b * pages_per_seq, dtype=torch.int32,
                                device="cuda").view(b, pages_per_seq)

    # Query [b * s, hq, d]; paged KV [pages, 2 (K, V), hkv, page, d].
    q, q_scale = to_fp8(torch.randn(b * s, hq, d, dtype=torch.bfloat16,
                                    device="cuda"))
    kv, kv_scale = to_fp8(torch.randn(b * pages_per_seq, 2, hkv, page, d,
                                      dtype=torch.bfloat16, device="cuda"))

    sm_scale = 1.0 / math.sqrt(d)
    kwargs = dict(
        qkv=(q, kv), input_layout=LAYOUT,
        workspace_buffer=torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8,
                                     device="cuda"),
        seq_lens=seq_lens, max_q_len=s, max_kv_len=s,
        bmm1_scale=sm_scale * q_scale * kv_scale, bmm2_scale=kv_scale,
        batch_size=b, cum_seq_lens_q=cum, cum_seq_lens_kv=cum,
        block_tables=block_tables,
        out=torch.zeros(b * s, hq, d, dtype=torch.bfloat16, device="cuda"),
        out_dtype=torch.bfloat16, mask_mode=cfg["mask"],
        window_left=cfg["window_left"], chunked_attention_size=cfg["chunk"])
    return kwargs, q_scale, kv_scale


def attended_pairs(cfg):
    """Number of (query, key) pairs the mask lets through, per head."""
    s, mask = cfg["seq"], cfg["mask"]
    if mask == "padding":
        n = s * s
    elif mask == "sliding_window":
        w = cfg["window_left"] + 1
        n = sum(min(i + 1, w) for i in range(s))
    elif mask == "chunked":
        c = cfg["chunk"]
        n = (s // c) * c * (c + 1) // 2 + (s % c) * (s % c + 1) // 2
    else:
        n = s * (s + 1) // 2
    return cfg["batch"] * n


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def reference(cfg, kwargs, q_scale, kv_scale, chunk=512):
    """fp32 attention of the dequantized inputs, one sequence at a time.

    The queries are processed in chunks, each against only the keys its mask
    can reach, with explicit fp32 math rather than SDPA: for fp32 inputs SDPA
    may fall back to its math backend, which materializes the whole score
    matrix (512 GiB for one 65536-token sequence with 32 heads).
    """
    b, s, d = cfg["batch"], cfg["seq"], cfg["head_dim"]
    hq, hkv = cfg["num_qo_heads"], cfg["num_kv_heads"]
    q, kv = kwargs["qkv"]
    pages_per_seq = kwargs["block_tables"].shape[1]
    out = torch.empty(b * s, hq, d, dtype=torch.float32, device="cuda")
    for i in range(b):
        # [hq, s, d] and [hkv, s, d] -> GQA heads expanded to [hq, s, d].
        qi = q[i * s:(i + 1) * s].float().transpose(0, 1) * q_scale
        pages = kv[kwargs["block_tables"][i].long()]
        k, v = (pages[:, j].float().transpose(0, 1).reshape(
            hkv, pages_per_seq * cfg["page_size"], d)[:, :s] * kv_scale
            for j in (0, 1))
        k = k.repeat_interleave(hq // hkv, dim=0)
        v = v.repeat_interleave(hq // hkv, dim=0)
        oi = torch.empty_like(qi)
        for q0 in range(0, s, chunk):
            q1 = min(q0 + chunk, s)
            mask = cfg["mask"]
            if mask == "padding":
                k0, k1 = 0, s
            elif mask == "sliding_window":
                k0, k1 = max(0, q0 - cfg["window_left"]), q1
            elif mask == "chunked":
                k0, k1 = q0 // cfg["chunk"] * cfg["chunk"], q1
            else:  # causal
                k0, k1 = 0, q1
            scores = qi[:, q0:q1] @ k[:, k0:k1].transpose(1, 2) / math.sqrt(d)
            if mask != "padding":
                rows = torch.arange(q0, q1, device="cuda").unsqueeze(1)
                cols = torch.arange(k0, k1, device="cuda").unsqueeze(0)
                if mask == "sliding_window":
                    lo = rows - cfg["window_left"]
                elif mask == "chunked":
                    lo = rows // cfg["chunk"] * cfg["chunk"]
                else:
                    lo = torch.zeros_like(rows)
                allowed = (cols <= rows) & (cols >= lo)
                scores.masked_fill_(~allowed, float("-inf"))
            oi[:, q0:q1] = scores.softmax(-1) @ v[:, k0:k1]
            del scores
        out[i * s:(i + 1) * s] = oi.transpose(0, 1)
    return out


def check(cfg, kwargs, q_scale, kv_scale):
    """Run the prefill once on a zeroed output and compare it with the
    reference. The tolerance is that of the upstream FP8 -> bf16 tests: the
    kernel also quantizes the softmax probabilities to FP8."""
    out = kwargs["out"]
    out.zero_()
    trtllm_fmha_v2_prefill(**kwargs)
    torch.cuda.synchronize()
    ok = torch.allclose(out.float(), reference(cfg, kwargs, q_scale, kv_scale),
                        rtol=4e-2, atol=8e-2)
    return "ok" if ok else "MISMATCH"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes",
                    default=str(Path(__file__).with_name("shapes.json")))
    ap.add_argument("--shape", help="time only the shape of this name")
    ap.add_argument("--check", action="store_true",
                    help="compare against a torch reference")
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--repeat-ms", type=int, default=200)
    a = ap.parse_args()

    spec = json.loads(Path(a.shapes).read_text())
    shapes = [s for s in spec["shapes"] if a.shape in (None, s["name"])]
    if not shapes:
        names = [s["name"] for s in spec["shapes"]]
        raise SystemExit(f"no shape named {a.shape!r} in {a.shapes}; "
                         f"names: {names}")
    device = torch.cuda.get_device_name()
    print(f"{'shape':<20}{'median us':>12}{'min us':>12}{'TFLOPS':>9}"
          f"{'iters':>7}" + ("  check" if a.check else ""))

    results = []
    for shape in shapes:
        cfg = {**spec.get("defaults", {}), **shape}
        kwargs, q_scale, kv_scale = make_inputs(cfg)
        row = {"name": cfg["name"]}
        if a.check:
            before = check(cfg, kwargs, q_scale, kv_scale)

        # The output is overwritten by every call; the work per call is
        # unchanged.
        times_ms = bench_gpu_time(lambda: trtllm_fmha_v2_prefill(**kwargs),
                                  enable_cupti=False, cold_l2_cache=True,
                                  repeat_time_ms=a.repeat_ms)
        median_ms = statistics.median(times_ms)
        flops = (4 * cfg["num_qo_heads"] * cfg["head_dim"]
                 * attended_pairs(cfg))
        row.update(median_us=median_ms * 1e3, min_us=min(times_ms) * 1e3,
                   tflops=flops / (median_ms * 1e-3) / 1e12,
                   iters=len(times_ms))
        if a.check:
            # Again after the timed calls, on the same inputs and buffers: a
            # kernel that skipped work on repeated calls passes only before.
            after = check(cfg, kwargs, q_scale, kv_scale)
            row["check"] = "ok" if before == after == "ok" else "MISMATCH"
        results.append(row)
        print(f"{row['name']:<20}{row['median_us']:>12.1f}"
              f"{row['min_us']:>12.1f}{row['tflops']:>9.1f}{row['iters']:>7}"
              + (f"  {row['check']}" if a.check else ""))

        # Free this shape's memory before building the next one.
        del kwargs
        torch.cuda.empty_cache()

    print(f"device: {device}")
    if a.json:
        Path(a.json).write_text(
            json.dumps({"device": device, "results": results}, indent=1))
    if any(r.get("check") == "MISMATCH" for r in results):
        raise SystemExit(
            "check failed: output differs from the torch reference")


if __name__ == "__main__":
    main()
