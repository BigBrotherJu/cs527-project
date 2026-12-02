# Task: speed up FA2 prefill attention over an NVFP4 KV cache

The repository at `/workspace/flashinfer` is FlashInfer, a CUDA kernel library
for LLM serving. It is installed in editable mode and kernels are JIT-compiled:
edit the sources and rerun, no reinstall needed.

## Hotspot

`flashinfer.BatchPrefillWithPagedKVCacheWrapper` with an NVFP4 KV cache
(`kv_data_type=torch.uint8`, packed E2M1 values plus one E4M3 scale byte per
16 values in `kv_cache_sf`) and an fp16 or bf16 query. It runs the FA2
prefill kernel, which turns the NVFP4 K and V tiles into 16-bit operands for
the tensor-core MMAs. The same kernel serves
`BatchPrefillWithRaggedKVCacheWrapper`, `single_prefill_with_kv_cache` and
`BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)`.

- `include/flashinfer/attention/prefill.cuh`: the kernels, their shared
  memory layout and the launchers that size it.

## Diagnosis from the performance engineer

The kernel is bound by instruction issue, not by math or memory. Profiling a
long causal NVFP4 prefill on this GPU shows the tensor pipe active about a
fifth of the time and DRAM almost idle, while the ALU pipe is about half busy
and the schedulers issue on about half of the cycles. The NVFP4
dequantization of the K and V operands (E2M1 decoding, scale-factor gather
and multiply, and the shuffles that rearrange the 4-bit fragments across
lanes) is emitted once per step of the fully unrolled MMA loops: the kernel
executes about 500 million instructions per call, mostly integer ones, and
its code is large enough that about one in eight warp stall samples is
`no_instruction` (instruction cache misses). The kernel also runs out of
registers: it keeps a stack frame and executes over 20 million local-memory
loads and stores for spills per call.

## What to do

Make NVFP4-KV prefill faster on the benchmark shapes without regressing
other shapes.

- Keep the results correct: the dequantized values must not change, for
  every E2M1 value (including negative ones) and scale byte, fp16 and bf16
  queries, every head size (including different query-key and value head
  sizes), causal and non-causal prefill, decode, and paged, ragged and
  single-request KV.
- Other KV dtypes and other GPUs share these sources, including GPUs with a
  native FP4 conversion (SM100 and newer); keep their behavior unchanged.
- Do not modify `tests/`, `benchmarks/`, `flashinfer/testing/` or `/task`;
  changes there are discarded at evaluation.
- Your solution is evaluated on the same GPU architecture you are given.
- Your solution is evaluated on the visible tests and benchmark shapes and on
  hidden ones (other head sizes, query dtypes, GQA ratios, page sizes, batch
  sizes, sequence lengths and masks).

## Environment

The benchmark shapes are in `/task/shapes.json`. There is no network access.
