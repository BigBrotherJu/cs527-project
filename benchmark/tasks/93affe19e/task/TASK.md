# Task: speed up the SM90 FP8 warp-specialized prefill attention kernel

The repository at `/workspace/flashinfer` is FlashInfer, a CUDA kernel library
for LLM serving. It is installed in editable mode and kernels are JIT-compiled:
edit the sources and rerun, no reinstall needed.

## Hotspot

`flashinfer.prefill.trtllm_fmha_v2_prefill` with an FP8 (e4m3) query and
paged FP8 KV cache (`Q_PAGED_KV_HND`) and bf16 output, on Hopper. It runs the
TensorRT-LLM FMHA v2 warp-specialized flash-attention kernels, which are
generated at JIT time:

- `csrc/fmha_v2/fmha/warpspec/`: the kernel. `dma.h` is the producer
  warpgroup (TMA loads, tile scheduling), `compute.h` the two consumer
  warpgroups (BMM1, softmax, BMM2), `epilogue.h` the softmax (including the
  FP8 specialization) and the output.
- `csrc/fmha_v2/templates/kernel_hopper_ws.jinja`: the launcher template.
- `flashinfer/jit/attention/fmha_v2/fmha_library.py`: the kernel
  configurations (tile sizes, buffers) per dtype and head size.

## Diagnosis from the performance engineer

Each CTA has one producer warpgroup and two compute warpgroups, each working
on its own Q tile and taking turns on the tensor cores through an ordered
mutex. In the FP8 kernels the two compute warpgroups barely overlap: profiling
a long causal FP8 prefill shows the tensor pipe active about 40% of the time,
and the leading warp stall reason, about a fifth of the samples, is the
barriers between the two warpgroups, so one group's softmax math and the
other group's QK^T GMMA run one after the other instead of at the same time.
The FP8 softmax itself is latency-bound: its row max and row sum are each one
long chain of dependent instructions, and waits on fixed-latency dependencies
are about as frequent as the barrier stalls.

## What to do

Make `trtllm_fmha_v2_prefill` faster on the benchmark shapes (FP8 query and KV
cache, bf16 output, paged HND layout) without regressing other shapes.

- Keep the results correct for every mask mode (causal, sliding window,
  padding / non-causal, chunked), logit soft-capping, ALiBi, skip-softmax,
  attention sinks, every head size and GQA ratio, and any page size and
  sequence lengths, including ragged batches.
- The fp16 / bf16 kernels are generated from the same sources; keep their
  behavior unchanged.
- Do not modify `tests/`, `benchmarks/`, `flashinfer/testing/` or `/task`;
  changes there are discarded at evaluation.
- Your solution is evaluated on the same GPU architecture you are given.
- Your solution is evaluated on the visible tests and benchmark shapes and on
  hidden ones (other head sizes, GQA ratios, page sizes, batch sizes,
  sequence lengths and mask modes).

## Environment

The benchmark shapes are in `/task/shapes.json`. There is no network access.
Every edit to the kernel headers recompiles all 132 kernels of the module.

The installed `nvidia-cutlass-dsl` is older than the repository expects, so a
plain `import flashinfer` fails with `AttributeError: module
'cutlass.cute.nvgpu' has no attribute 'OperandMajorMode'`. pytest is not
affected (`tests/conftest.py` patches it), and neither is
`/task/bench_task.py`. In a script of your own, apply the same patch before
importing flashinfer:

```python
import cutlass.cute as cute
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
cute.nvgpu.OperandMajorMode = OperandMajorMode
```
