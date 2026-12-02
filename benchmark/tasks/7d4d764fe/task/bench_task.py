"""Time flashinfer.fused_moe.bgmv_moe_shrink alone on a fixed set of shapes.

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

Only the shrink call is timed; its inputs are built once per shape. Timing
uses CUDA events with a cold L2 before every iteration, and the median per
shape is reported. CUDA events rather than CUPTI, because the image has no
cupti-python and every arm of a comparison must use the same timer.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch

from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr
from flashinfer.testing import bench_gpu_time

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def make_inputs(cfg, seed=0):
    """Random inputs for one shape, in bgmv_moe_shrink's argument order.

    Each token is routed to top_k random experts and uses one random LoRA
    adapter. Returns (args, kwargs, lora_a), where lora_a is the list of
    per-slice weight banks that the reference reads directly.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = dict(device="cuda", generator=g)
    rank, hidden, tokens = cfg["rank"], cfg["hidden"], cfg["tokens"]
    experts, top_k = cfg["num_experts"], cfg["top_k"]
    loras, slices = cfg["num_loras"], cfg["num_slices"]
    dtype = DTYPES[cfg["dtype"]]
    per_pair_input = cfg["per_pair_input"]
    pairs = tokens * top_k

    # LoRA-A weights, [loras, experts, rank, hidden] per slice. The kernel
    # reaches them through a [slices, experts] table of base pointers plus a
    # stride.
    lora_a = [torch.randn(loras, experts, rank, hidden, dtype=dtype, **rnd)
              * 0.01 for _ in range(slices)]
    w_ptr = torch.zeros(slices, experts, dtype=torch.int64, device="cuda")
    for s in range(slices):
        lora_stride = fill_w_ptr(w_ptr, lora_a[s], experts, s)

    # Activations: one row per token, or one per pair with per_pair_input.
    # Routing: pair p belongs to token p // top_k and goes to expert_ids[p].
    rows = pairs if per_pair_input else tokens
    x = torch.randn(rows, hidden, dtype=dtype, **rnd) * 0.1
    sorted_token_ids = torch.arange(tokens, device="cuda").repeat_interleave(
        top_k)
    expert_ids = torch.randint(0, experts, (pairs,), dtype=torch.int64, **rnd)
    lora_indices = torch.randint(0, loras, (tokens,), dtype=torch.int64, **rnd)

    # Output: one rank-wide row per pair and slice, in the input dtype.
    y = torch.zeros(slices, pairs, rank, dtype=dtype, device="cuda")

    args = (y, x, w_ptr, sorted_token_ids, expert_ids, lora_indices,
            lora_stride)
    return args, {"per_pair_input": per_pair_input}, lora_a


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def reference(args, kwargs, lora_a, chunk=256):
    """In fp32, for every slice s and pair p:
    y[s, p] = lora_a[s][lora, expert] @ x[row]
    where row is p with per_pair_input, else the pair's token.

    Pairs are processed in chunks to bound the memory of the gathered weights.
    """
    _, x, _, sorted_token_ids, expert_ids, lora_indices, _ = args
    pairs = sorted_token_ids.numel()
    rank = lora_a[0].shape[2]
    out = torch.zeros(len(lora_a), pairs, rank, dtype=torch.float32,
                      device="cuda")
    lora_ids = lora_indices[sorted_token_ids]
    rows = (torch.arange(pairs, device="cuda") if kwargs["per_pair_input"]
            else sorted_token_ids)
    for s, w in enumerate(lora_a):
        for p0 in range(0, pairs, chunk):
            p = slice(p0, p0 + chunk)
            # [chunk, rank, hidden]
            w_sel = w[lora_ids[p], expert_ids[p]].float()
            out[s, p] = torch.bmm(w_sel,
                                  x[rows[p]].float().unsqueeze(-1)).squeeze(-1)
    return out


def check(args, kwargs, lora_a):
    """Run shrink once on a zeroed output and compare it with the reference.

    The output is in the input dtype, so the tolerance allows for rounding
    the fp32 result to bf16 / fp16.
    """
    y = args[0]
    y.zero_()
    bgmv_moe_shrink(*args, **kwargs)
    torch.cuda.synchronize()
    ok = torch.allclose(y.float(), reference(args, kwargs, lora_a),
                        rtol=1e-2, atol=1e-3)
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
    print(f"{'shape':<26}{'median us':>12}{'min us':>10}{'iters':>7}"
          + ("  check" if a.check else ""))

    results = []
    for shape in shapes:
        cfg = {**spec.get("defaults", {}), **shape}
        args, kwargs, lora_a = make_inputs(cfg)
        row = {"name": cfg["name"]}
        if a.check:
            before = check(args, kwargs, lora_a)

        # shrink accumulates into y, so the timed calls keep adding to the
        # same buffer; the work per call is unchanged.
        times_ms = bench_gpu_time(bgmv_moe_shrink, input_args=args,
                                  input_kwargs=kwargs, enable_cupti=False,
                                  cold_l2_cache=True,
                                  repeat_time_ms=a.repeat_ms)
        row.update(median_us=statistics.median(times_ms) * 1e3,
                   min_us=min(times_ms) * 1e3, iters=len(times_ms))
        if a.check:
            # Again after the timed calls, on the same inputs and buffers: a
            # kernel that skipped work on repeated calls passes only before.
            after = check(args, kwargs, lora_a)
            row["check"] = "ok" if before == after == "ok" else "MISMATCH"
        results.append(row)
        print(f"{row['name']:<26}{row['median_us']:>12.2f}"
              f"{row['min_us']:>10.2f}{row['iters']:>7}"
              + (f"  {row['check']}" if a.check else ""))

        # Free this shape's weights before building the next one.
        del args, kwargs, lora_a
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
