# Adding a task

How to choose and write a new task. [README.md](../README.md) (Task format) is the reference for the files and `task.toml` fields; this guide is about the choices behind them and the mistakes that would make a task judge patches wrongly. `benchmark/tasks/c3f7334d4` is a complete example of everything below.

## 1. Choose the upstream change

- **A merged performance PR.** Its main point should be the speed of one kernel (or a few closely related ones). The upstream commit is the reference solution: `ref_commit` is its full 40-character hash, and it must not be a merge commit (the image build refuses one). The task image holds the commit's parent, the code the agent starts from.
- **The kernel must build without a GPU.** `build_cmd` runs in the agent's container, which has no GPU, before every `buildrun` command. FlashInfer's JIT modules qualify. A kernel that is compiled only when it first runs on a GPU (e.g. Triton) does not fit the CPU/GPU split as it is.
- **Upstream tests must reach the kernel**, and they must run, not skip, on every architecture in `supported_sm`. On an architecture where they skip, a patch cannot be judged, so leave it out.
- **Record when the code became public** (`pr_created_at`, `pr_merged_at`): a model whose training cutoff is later may have seen the solution.
- **`ci_image`** is the FlashInfer CI image that `ci/docker-tags.yml` names at the parent commit, pinned by digest.

## 2. `task.toml`

- **`build_cmd`** compiles the modules the visible tests and `bench_task.py` load, and nothing else, and must succeed in the agent's read-only container: it may write only to the repository and the JIT cache. Every module those runs load must be in it: a module it leaves out is compiled on the GPU host, while the run holds the GPU, after every edit of a header it includes.
- **`max_jobs`** is the number of the module's compile units that take long (count its `.cu` files; a quick unit such as a Python binding does not count). ninja cannot use more jobs than that, and the launchers run cores / `max_jobs` agents at a time.
- **`profile.kernel`** is an `ncu -k` regex that matches the task's kernels and nothing else. **`profile.shape`** is the name of a visible shape on which the kernel's real bottleneck shows, large enough not to be dominated by launch overhead.
- **`visible_tests`** are pytest arguments (files or node ids). Say in a comment which of them skip on which architecture. They must not compile modules unrelated to the task: an upstream test file's warm-up fixture (e.g. `warmup_jit`, which builds a whole grid of dtypes and head sizes whatever `-k` selects) or `tests/attention/conftest.py`'s prebuild (which picks modules by test function, not by the selected parameters) can pull in dozens of modules, all recompiled on the GPU host after each kernel edit. Check the image's JIT cache after the warm-up: it should hold only the modules of `build_cmd`. If the upstream tests cannot be narrowed to those, write the task's own test file in `task/` (e.g. `task/test_visible_<name>.py`, visible to the agent at `/task`) with its own reference and use `["/task/test_visible_<name>.py", "-p", "no:cacheprovider"]`: outside `tests/`, pytest loads none of the repository's `conftest.py` files (rootdir `/task`, read-only, hence no cache). The upstream tests still run in evaluation through the hidden tests.
- **`hidden_test_dir`** is the directory of the upstream tests, so the hidden tests run under the same `conftest.py`.

## 3. `task/TASK.md` (the prompt)

- **Hotspot:** the Python entry point and the source files of the kernel and its dispatch.
- **Diagnosis:** what profiling shows, as a performance engineer would hand it over (e.g. which loads are poorly coalesced). Do not give away the solution.
- **What to do:** faster on the benchmark shapes without regressing other shapes and dtypes, plus the correctness constraints specific to the kernel (its semantics, modes and edge cases).
- **Rules that must match evaluation:** the paths whose edits are discarded must be exactly `PROTECTED` in `benchmark/evaluation/container/prepare.sh` (today `tests/`, `benchmarks/`, `conftest.py`, `flashinfer/testing/`) plus `/task`. Say that the solution is evaluated on the same architecture, and on hidden tests and shapes, naming which dimensions vary but not their values.
- **Environment:** where the shapes file is, and that there is no network.

## 4. `task/bench_task.py`

Its interface is fixed by README.md (Task format), because the image build and evaluation run it: the four ways to pick shapes (default file or `--shapes FILE`, all shapes or `--shape NAME`), `--check`, `--json` with `device` and each result's `name` and `median_us`, `--repeat-ms`, and a non-zero exit when a check fails. Spell out these uses in its docstring, as c3f7334d4's does. When writing one:

- **Time only the task's operation.** Build the inputs, including anything the operation consumes from earlier steps, once per shape, outside the timed call.
- **Time with `flashinfer.testing.bench_gpu_time`** (CUDA events, cold L2 before every iteration) and report the median per shape. Evaluation discards patch edits to `flashinfer/testing/`, so a patch cannot change the timer. If you time with anything else in the repository, add its path to `PROTECTED` and to TASK.md.
- **Repeated calls use the same buffers.** If the operation accumulates into its output, say so in a comment; the work per call must not change.
- **The reference** is an independent PyTorch implementation in fp32 (chunked if it would gather too much memory), with tolerances that fit the kernel's precision.
- **Check before and after the timed calls.** One check before would pass a kernel that does the work only on the first call with the same buffers.
- **Deterministic, realistic inputs:** a fixed seed, and value distributions like real ones (e.g. routing).
- **Free each shape's memory** before building the next one.
- Import only the repository, PyTorch and the standard library, and read only `/task` and the files passed to it.

## 5. Shapes

Both files are `{"defaults": {...}, "shapes": [{"name": ..., ...}]}`: each shape overrides the defaults. Names are unique and stable (results are keyed by them), one shape per line.

- **Visible shapes (`task/shapes.json`)** are the configurations of the upstream benchmark, with the same names: real workloads, and what the upstream PR was about.
- **Hidden shapes (`eval/hidden_shapes.json`)** test whether a speedup generalizes. Vary every dimension the kernel dispatches on (e.g. rank, hidden size, token count, dtype, top-k, slices) to values the agent never timed, and include the corners where a naive change can regress (e.g. small batches on another code path). Stay within what the kernel supports (compiled ranks and sizes).
- **Not too small:** a shape that takes a few microseconds measures mostly launch overhead and noise. Keep most shapes where kernel time dominates, and only a few small corners on purpose.
- **Not too many:** each shape is timed for every arm in every round. About 10 to 15 per file is plenty.
- **Fit in memory**, including the fp32 reference check.

## 6. Hidden tests (`eval/test_hidden_*.py`)

- **Breadth, not realism:** a grid over the kernel's semantics and edge cases that the benchmark cannot express (every compiled variant, every mode, invalid or padded entries, odd sizes, every dtype), at small sizes so that the suite is fast.
- **Their own reference**, written independently of `bench_task.py`'s, so that one mistake does not pass both.
- **No GPU-architecture checks:** evaluation runs only on `supported_sm`, which is defined once, in `task.toml`.
- **They must pass on the unmodified code and with `ref.patch`.** Evaluation requires every test to have the same outcome as on the unmodified code, so a test that fails there can detect nothing.
- The docstring says what the visible tests miss and these cover.

## 7. Validate

On a GPU of each supported architecture you will use:

```bash
python3 -m benchmark.image.build <id> 0
R=benchmark/tasks/<id>/eval/ref.patch
python3 -m benchmark.evaluation.correctness <id> none local-results/<id>/base 0
python3 -m benchmark.evaluation.correctness <id> $R local-results/<id>/ref 0 --base local-results/<id>/base
python3 -m benchmark.evaluation.perf <id> local-results/<id>/perf 0 5 base=none ref=$R
```

Expect every step of the base to pass, the reference to be correct with the same test outcomes as the base, and `perf/summary.txt` to show the reference faster on the visible and the hidden shapes, with no shape far below 1x. Then run one short agent run (e.g. `-c agent.step_limit=15`) and `benchmark.evaluation.runs` on it, to see that `build_cmd` works in the agent's container and the run is evaluated. Note the reference's speedups in README.md.
