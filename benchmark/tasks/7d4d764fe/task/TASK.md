# Task: speed up the MoE BGMV shrink kernel at decode batch sizes

The repository at `/workspace/flashinfer` is FlashInfer, a CUDA kernel library
for LLM serving. It is installed in editable mode and kernels are JIT-compiled:
edit the sources and rerun, no reinstall needed.

## Hotspot

`flashinfer.fused_moe.bgmv_moe_shrink`, the shrink step of multi-LoRA MoE
(`y[slice, pair, :] += lora_a[expert, lora] @ x[token]`). The CUDA kernels and
their dispatch are in `csrc/bgmv_moe/moe_bgmv_impl.cuh`; the shrink kernel's
tiling and pipeline parameters are in `csrc/bgmv_moe/kernel_config.h`.

## Diagnosis from the performance engineer

At decode batch sizes (a few dozen (token, expert) pairs or fewer) the shrink
kernel is launch-starved. Its grid has one thread block per group of four
pairs, per eight rank columns and per slice, so a decode call launches only a
handful of blocks and most SMs stay idle. Each of those blocks also reserves
most of an SM's shared memory for a three-stage asynchronous copy pipeline
that stages the input and weight tiles, which limits occupancy to one block
per SM; with so few pairs per block there is little reuse of the staged tiles
to pay for that. Profiling a decode shape shows very low SM throughput and a
kernel time far above what the bytes it reads would take at memory bandwidth.
At large batch sizes the grid fills the GPU and the kernel behaves well.

## What to do

Make `bgmv_moe_shrink` faster on the decode benchmark shapes without
regressing the other shapes and dtypes it supports.

- Keep the results correct: `y` is accumulated in place (`+=`) in the input's
  dtype with fp32 accumulation inside the kernel; pairs whose LoRA id is
  negative, or whose `sorted_token_ids` entry is outside `[0, num_tokens)`,
  leave `y` untouched; both `per_pair_input` modes (input row per token or
  per pair), several slices, and every compiled hidden size and rank.
- Do not modify `tests/`, `benchmarks/`, `flashinfer/testing/` or `/task`;
  changes there are discarded at evaluation.
- Your solution is evaluated on the same GPU architecture you are given.
  Architecture-specific paths are fine; keep the kernel's existing
  architecture checks working.
- Your solution is evaluated on the visible tests and benchmark shapes and on
  hidden ones (other hidden sizes, ranks, token counts, top-k, slice counts,
  `per_pair_input` and fp16).

## Environment

The benchmark shapes are in `/task/shapes.json`. There is no network access.
