"""Time FA2 attention over an NVFP4 KV cache alone on a fixed set of shapes:
flashinfer.BatchPrefillWithPagedKVCacheWrapper.run (kind "prefill") and
flashinfer.BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True).run
(kind "decode").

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

Only run() is timed; the inputs, the wrapper and its plan() are built once
per shape. Timing uses CUDA events with a cold L2 before every iteration,
and the median per shape is reported. CUDA events rather than CUPTI, because
the image has no cupti-python and every arm of a comparison must use the same
timer. Results also report TFLOPS: 4 * qo heads * head_dim * (number of
unmasked query-key pairs).
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.testing import bench_gpu_time

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
LAYOUT = "NHD"
WORKSPACE_BYTES = 128 * 1024 * 1024
SF_VEC = 16  # E2M1 values per E4M3 scale byte
# |E2M1| for magnitude codes 0..7; bit 3 of a code is the sign.
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# E4M3 encodings of 0.25, 0.5, 1.0 and 2.0: the scale bytes used.
SF_BYTES = torch.tensor([40, 48, 56, 64], dtype=torch.uint8)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def dequantize(packed, sf):
    """fp32 values of an NVFP4 tensor: packed [..., d / 2] uint8 holding
    value 2i in the low and value 2i + 1 in the high nibble of byte i, and
    sf [..., d / 16] E4M3 scale bytes."""
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    mag = E2M1.to(packed.device)[codes & 7]
    val = torch.where(codes >= 8, -mag, mag)
    scale = sf.view(torch.float8_e4m3fn).float().repeat_interleave(SF_VEC, -1)
    return val * scale


def make_inputs(cfg, seed=0):
    """Random inputs and a planned wrapper for one shape. Returns
    (run_kwargs, wrapper, qo_len): run_kwargs are wrapper.run's arguments."""
    torch.manual_seed(seed)
    b, kv_len, page = cfg["batch"], cfg["kv_len"], cfg["page_size"]
    hq, hkv, d = cfg["num_qo_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dtype = DTYPES[cfg["q_dtype"]]
    qo_len = cfg["qo_len"] if cfg["kind"] == "prefill" else 1

    # Each request's pages are contiguous.
    pages_per_seq = (kv_len + page - 1) // page
    num_pages = b * pages_per_seq
    kv_indptr = torch.arange(b + 1, dtype=torch.int32,
                             device="cuda") * pages_per_seq
    kv_indices = torch.arange(num_pages, dtype=torch.int32, device="cuda")
    last_page_len = torch.full((b,), (kv_len - 1) % page + 1,
                               dtype=torch.int32, device="cuda")

    # NHD paged NVFP4 KV: [pages, 2 (K, V), page, hkv, d / 2] packed values,
    # [pages, 2, page, hkv, d / 16] scale bytes; random signs and codes.
    kv_cache = torch.randint(0, 256, (num_pages, 2, page, hkv, d // 2),
                             dtype=torch.uint8, device="cuda")
    sf_idx = torch.randint(0, len(SF_BYTES), (num_pages, 2, page, hkv,
                                              d // SF_VEC), device="cuda")
    kv_cache_sf = SF_BYTES.to("cuda")[sf_idx]
    q = torch.randn(b * qo_len, hq, d, dtype=dtype, device="cuda")

    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    common = dict(pos_encoding_mode="NONE", logits_soft_cap=0.0,
                  kv_data_type=torch.uint8, q_data_type=dtype)
    if cfg["kind"] == "prefill":
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace,
                                                                 LAYOUT)
        qo_indptr = torch.arange(b + 1, dtype=torch.int32,
                                 device="cuda") * qo_len
        wrapper.plan(qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv,
                     d, page, causal=cfg["causal"], **common)
    else:
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, LAYOUT, use_tensor_cores=True)
        wrapper.plan(kv_indptr, kv_indices, last_page_len, hq, hkv, d, page,
                     **common)
    run_kwargs = dict(q=q, paged_kv_cache=kv_cache, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=kv_cache_sf, out=torch.zeros_like(q))
    return run_kwargs, wrapper, qo_len


def attended_pairs(cfg, qo_len):
    """Number of (query, key) pairs the mask lets through, per head."""
    kv_len = cfg["kv_len"]
    if cfg["kind"] == "decode" or not cfg["causal"]:
        n = qo_len * kv_len
    else:
        # Bottom-right aligned: query i sees keys up to kv_len - qo_len + i.
        n = sum(kv_len - qo_len + i + 1 for i in range(qo_len))
    return cfg["batch"] * n


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def reference(cfg, run_kwargs, qo_len):
    """fp32 attention of the dequantized KV cache, one request at a time.
    The causal mask is aligned to the bottom right (the last query token sees
    every key), as in FlashInfer."""
    b, kv_len, page = cfg["batch"], cfg["kv_len"], cfg["page_size"]
    hq, hkv, d = cfg["num_qo_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    q = run_kwargs["q"]
    pages_per_seq = (kv_len + page - 1) // page
    causal = cfg["kind"] == "prefill" and cfg["causal"]
    out = torch.empty(q.shape, dtype=torch.float32, device="cuda")
    for i in range(b):
        own = slice(i * pages_per_seq, (i + 1) * pages_per_seq)
        pages = dequantize(run_kwargs["paged_kv_cache"][own],
                           run_kwargs["kv_cache_sf"][own])
        # [pages, 2, page, hkv, d] -> K, V [hq, kv_len, d]
        k, v = (pages[:, j].reshape(-1, hkv, d)[:kv_len].transpose(0, 1)
                .repeat_interleave(hq // hkv, dim=0) for j in (0, 1))
        qi = q[i * qo_len:(i + 1) * qo_len].float().transpose(0, 1)
        if causal and qo_len != kv_len:
            rows = torch.arange(qo_len, device="cuda").unsqueeze(1)
            cols = torch.arange(kv_len, device="cuda").unsqueeze(0)
            oi = F.scaled_dot_product_attention(
                qi, k, v, attn_mask=cols <= rows + (kv_len - qo_len))
        else:
            oi = F.scaled_dot_product_attention(qi, k, v, is_causal=causal)
        out[i * qo_len:(i + 1) * qo_len] = oi.transpose(0, 1)
    return out


def check(cfg, run_kwargs, wrapper, qo_len):
    """Run once on a zeroed output and compare it with the reference. The
    kernel computes in the query's 16-bit dtype, hence the tolerance."""
    out = run_kwargs["out"]
    out.zero_()
    wrapper.run(**run_kwargs)
    torch.cuda.synchronize()
    ok = torch.allclose(out.float(), reference(cfg, run_kwargs, qo_len),
                        rtol=5e-2, atol=1e-1)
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
    print(f"{'shape':<32}{'median us':>12}{'min us':>12}{'TFLOPS':>9}"
          f"{'iters':>7}" + ("  check" if a.check else ""))

    results = []
    for shape in shapes:
        cfg = {**spec.get("defaults", {}), **shape}
        run_kwargs, wrapper, qo_len = make_inputs(cfg)
        row = {"name": cfg["name"]}
        if a.check:
            before = check(cfg, run_kwargs, wrapper, qo_len)

        # run() overwrites the output on every call; the work per call is
        # unchanged.
        times_ms = bench_gpu_time(lambda: wrapper.run(**run_kwargs),
                                  enable_cupti=False, cold_l2_cache=True,
                                  repeat_time_ms=a.repeat_ms)
        median_ms = statistics.median(times_ms)
        flops = (4 * cfg["num_qo_heads"] * cfg["head_dim"]
                 * attended_pairs(cfg, qo_len))
        row.update(median_us=median_ms * 1e3, min_us=min(times_ms) * 1e3,
                   tflops=flops / (median_ms * 1e-3) / 1e12,
                   iters=len(times_ms))
        if a.check:
            # Again after the timed calls, on the same inputs and buffers: a
            # kernel that skipped work on repeated calls passes only before.
            after = check(cfg, run_kwargs, wrapper, qo_len)
            row["check"] = "ok" if before == after == "ok" else "MISMATCH"
        results.append(row)
        print(f"{row['name']:<32}{row['median_us']:>12.1f}"
              f"{row['min_us']:>12.1f}{row['tflops']:>9.1f}{row['iters']:>7}"
              + (f"  {row['check']}" if a.check else ""))

        # Free this shape's memory before building the next one.
        del run_kwargs, wrapper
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
