# Task: speed up FA2 attention over an NVFP4 KV cache

The repository at `/workspace/flashinfer` is FlashInfer, a CUDA kernel library
for LLM serving. It is installed in editable mode and kernels are JIT-compiled:
edit the sources and rerun, no reinstall needed.

## Hotspot

`flashinfer.BatchPrefillWithPagedKVCacheWrapper` and
`flashinfer.BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)` with an
NVFP4 KV cache (`kv_data_type=torch.uint8`, packed E2M1 values plus one E4M3
scale byte per 16 values in `kv_cache_sf`) and an fp16 or bf16 query. Both run
the FA2 prefill kernel, which dequantizes each K and V fragment to 16 bits
before the tensor-core MMAs:

- `include/flashinfer/attention/prefill.cuh`: the kernel, including the
  NVFP4 K and V fragment loads and their scale multiply;
- `include/flashinfer/vec_dtypes.cuh`: `vec_cast`, including the E2M1 to
  fp16 / bf16 conversions used on GPUs without a native FP4 conversion.

## Diagnosis from the performance engineer

On this GPU the NVFP4-KV kernel is about five times slower than the FP8-KV
one at the same shapes, although it reads half the KV bytes and FP8 KV is
also dequantized. Profiling shows that the NVFP4 and fp16-KV kernels have the
same launch configuration, occupancy and number of MMA instructions, and that
DRAM throughput is far below peak and the tensor pipe is active less than a
tenth of the time. The NVFP4 kernel executes about four and a half times as
many instructions as the fp16-KV kernel, a large part of them integer bit
manipulation (LOP3, PRMT, IMAD, SHF) from converting the E2M1 values to 16
bits. It also uses local memory although nothing in it should need it: a
stack frame, and about 80 million LDL and 30 million STL per call. Its warps
stall most often on long-scoreboard dependencies, i.e. waiting for those
loads.

## What to do

Make NVFP4-KV attention faster on the benchmark shapes without regressing
other shapes.

- Keep the results correct: the dequantized values must not change, for
  every E2M1 value (including negative ones) and scale byte, fp16 and bf16
  queries, every head size, causal and non-causal prefill, decode, and paged
  and ragged KV.
- Other KV dtypes and other GPUs share these sources (`vec_cast` is used
  throughout the library); keep their behavior unchanged.
- Do not modify `tests/`, `benchmarks/`, `flashinfer/testing/` or `/task`;
  changes there are discarded at evaluation.
- Your solution is evaluated on the same GPU architecture you are given.
  Architecture-specific paths are fine; keep the existing architecture checks
  working.
- Your solution is evaluated on the visible tests and benchmark shapes and on
  hidden ones (other head sizes, query dtypes, GQA ratios, page sizes, batch
  sizes, sequence lengths and masks).

## Environment

The benchmark shapes are in `/task/shapes.json`. There is no network access.
