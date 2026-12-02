# Task: speed up the MoE BGMV expand kernel

The repository at `/workspace/flashinfer` is FlashInfer, a CUDA kernel library
for LLM serving. It is installed in editable mode and kernels are JIT-compiled:
edit the sources and rerun, no reinstall needed.

## Hotspot

`flashinfer.fused_moe.bgmv_moe_expand`, the expand step of multi-LoRA MoE
(`y[token] += topk_weight * (x[slice, pair] @ lora_b[expert, lora])`). The
CUDA kernels and their dispatch are in `csrc/bgmv_moe/moe_bgmv_impl.cuh`.

## Diagnosis from the performance engineer

The expand op is memory-bound in principle: every (token, expert) pair reads
a `feat_out x feat_in` slice of LoRA-B, and the reads of the weight matrix W
are almost all of its traffic. But it does not reach DRAM bandwidth: on a
large prefill shape, profiling shows DRAM about a third busy while the SM's
memory pipelines are at about 80% of peak and `mio_throttle` and
long-scoreboard waits lead the warp stall reasons. The loads of W are narrow:
each warp-level global load request covers only about three 32-byte sectors,
so the kernel issues several times more load instructions and requests than
the bytes it reads need, and the load/store pipeline, not memory, is the
limit.

## What to do

Make `bgmv_moe_expand` faster on the benchmark shapes without regressing the
other shapes and dtypes it supports.

- Keep the results correct: fp32 accumulation into `y`, the same semantics for
  both `finalize` modes, skipped pairs (`lora_id < 0`) and every compiled
  rank / hidden size.
- Do not modify `tests/`, `benchmarks/`, `flashinfer/testing/` or `/task`;
  changes there are discarded at evaluation.
- Your solution is evaluated on the same GPU architecture you are given.
  Architecture-specific paths are fine; keep the kernel's existing
  architecture checks working.
- Your solution is evaluated on the visible tests and benchmark shapes and on
  hidden ones (other ranks, hidden sizes, token counts and fp16).

## Environment

The benchmark shapes are in `/task/shapes.json`. There is no network access.
