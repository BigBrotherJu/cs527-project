# RealFlashInferBench

*(Working name.)* A benchmark of real-world GPU kernel optimization tasks taken from [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

<!-- , and an experiment on how much profiler feedback helps a coding agent solve them. -->

It is unrelated to FlashInfer's own [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench), which asks models to write kernels from specifications.

Each task is a performance commit merged into FlashInfer. The agent starts from the commit's parent, is told the hotspot and the bottleneck, and has to make the kernel faster without breaking it; the upstream commit serves as the reference solution.

**Status:** one task, `c3f7334d4`, validated on H100 (SM90).

## Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Task format](#task-format)
- [Benchmark](#benchmark)
- [Agent experiment](#agent-experiment)

## Overview

**Tasks.** A task consists of:

1. **an environment**: a Docker image with the parent of the upstream commit, its dependencies, and the kernels compiled in advance (agents and evaluation run offline);
2. **visible components**: a prompt that names the hotspot and the bottleneck, the existing FlashInfer tests that reach the kernel, and a micro-benchmark with the shapes of the repository's own benchmark;
3. **hidden components**, used only in evaluation: additional tests and benchmark shapes that differ from the visible ones;
4. **a reference solution**: the upstream commit.

**Evaluation.** A patch is correct if it passes the visible and hidden tests, matches a PyTorch reference on the visible and hidden shapes, and leaves every test with the same outcome as the unmodified code (so no test can pass by being skipped). Its performance is the speedup over the unmodified code, measured in interleaved rounds with a locked SM clock.

**Agent experiment.** In a *delegated* setting, where the hotspot and the bottleneck are given, how much does profiler feedback help? The same agent runs in five arms that differ only in its feedback tools, from test results alone to full Nsight Compute reports (see [Arms](#arms)).

## Requirements

- A Linux machine with an NVIDIA GPU of an architecture the task supports. It has to be a VM or bare metal, not a container: the agent experiment starts its own containers and controls which of them may use the GPU performance counters.
- Docker with the NVIDIA Container Toolkit. The scripts call plain `docker` (mini-swe-agent cannot use `sudo docker`), so add yourself to the docker group once and log in again: `sudo usermod -aG docker $USER`.
- Python 3.11 or newer on the host.
- `sudo nvidia-smi`, to lock the SM clock during timing (or pass `--no-lock-clocks`).
- For the agent experiment only: mini-swe-agent, a model API key, and GPU performance counters restricted to admins (see [Setup](#setup)).

All commands run from this directory with `python3 -m`.

## Quick start

Build the task image, then evaluate the unmodified code and the reference solution on GPU 0:

```bash
python3 -m benchmark.image.build c3f7334d4 0

R=benchmark/tasks/c3f7334d4/eval/ref.patch
python3 -m benchmark.evaluation.correctness c3f7334d4 none local-results/base 0
python3 -m benchmark.evaluation.correctness c3f7334d4 $R local-results/ref 0 --base local-results/base
python3 -m benchmark.evaluation.perf c3f7334d4 local-results/perf 0 5 base=none ref=$R
```

The reference should be correct with the same test outcomes as the base, and `local-results/perf/summary.txt` should show its speedup (about 1.30x on the visible and 1.68x on the hidden shapes on H100).

## Repository layout

`agent/` uses `benchmark/`, never the other way round.

```
benchmark/                     tasks and their evaluation; any patch can be scored
  tasks/<id>/                  one directory per task (see Task format)
  task.py                      reads task.toml; paths, image names, mounts, GPU lock
  image/                       building task images
    Dockerfile                 the task image: the parent commit on its CI image
    build.py                   docker build + warm-up on a GPU + docker commit
  evaluation/                  evaluating patches
    correctness.py             tests and reference checks for one patch
    perf.py                    interleaved, clock-locked timing of several patches
    test_counts.py             per-test outcomes, compared with the baseline
    summarize_perf.py          speedups and clock report from perf's rounds
    container/prepare.sh       applies a patch inside an evaluation container
agent/                         the agent experiment
  run_agent.py                 one mini-swe-agent run
  run_agents.py                several runs per arm, in parallel
  gpu_tools.py                 run_tests / bench / profile for GPU-less agent containers
  prompt.yaml                  the agent's prompt templates
  container/profile_task.py    the profile tool, inside a GPU worker
  eval_runs.py                 evaluates every run of a task
  summarize_runs.py            per-run and per-arm tables
local-results/                 results kept locally (not in git)
```

## Task format

Each task is a directory `benchmark/tasks/<id>/`, named after the short hash of its upstream commit:

```
task.toml        the task's configuration (below)
task/            files the agent sees, at /task in the image: TASK.md (the
                 prompt), bench_task.py (the micro-benchmark), shapes.json
                 (the visible benchmark shapes)
eval/            evaluation only: ref.patch (the upstream diff), test_hidden_*.py
                 (hidden tests), hidden_shapes.json (hidden benchmark shapes)
```

`task.toml` fields (comments in it explain only what is specific to that task):

| field | meaning | used by |
|---|---|---|
| `title`, `upstream_pr` | name of the task and link to the upstream PR | documentation |
| `pr_created_at`, `pr_merged_at` | when the upstream PR was opened and merged (UTC). The code was public from the first, so a model whose training cutoff falls after it may have seen the solution | documentation, task selection |
| `ref_commit` | the upstream commit that made the optimization (full hash). Its diff is the reference solution; the task image holds its parent, the code the agent starts from | `image.build` |
| `base_image` | the image the task image is built on: the FlashInfer CI image that `ci/docker-tags.yml` names at the parent commit, pinned by digest | `image.build` |
| `supported_sm` | GPU architectures the task runs on: those its tests cover. Elsewhere the tests skip themselves, so a patch could not be judged | every script, via `task.load_task` |
| `visible_tests` | upstream tests that reach the kernel. The agent's `run_tests` and the correctness evaluation run them; the image build runs them once, then `bench_task.py`, so compiled JIT modules and cubins are in the image | `image.build`, `evaluation.correctness`, `run_tests` |
| `hidden_test_dir` | directory of the repository into which evaluation copies the hidden tests, next to the visible ones so both run under the same `conftest.py` | `evaluation.correctness` |
| `build_cmd` | compiles the JIT module of the task's kernel. It runs in the agent's GPU-less container before each tool call, so the GPU worker only loads the module | `gpu_tools` |
| `profile.kernel` | `ncu -k` regex: the kernels the `profile` tool reports on | `gpu_tools` |
| `profile.shape` | shape in `task/shapes.json` that `profile` uses when the agent names none | `gpu_tools`, the agent's prompt |

## Benchmark

### Architectures

Images are per GPU architecture, `kernel-task/<id>:sm<arch>` (`sm90` on H100), because the compiled kernels in an image serve only the architecture they were built on. Build a task once on each architecture you need. Results (baseline, reference and agent alike) hold for one architecture and are never mixed across architectures; the summaries refuse results from different devices. `c3f7334d4` has been validated on SM90 only; its SM10x path is wired up but untested.

### Build a task image

```bash
python3 -m benchmark.image.build <task_id> [gpu]
```

This builds `kernel-task/<id>:base` from `base_image` (no GPU needed), then runs the visible tests and `bench_task.py` once on the GPU so that the JIT modules are compiled and the cubins downloaded, and commits the result as `kernel-task/<id>:sm<arch>`. It takes about 15 minutes for `c3f7334d4`.

### Correctness

```bash
python3 -m benchmark.evaluation.correctness <task_id> <patch|none> <out_dir> [gpu] [--base <base_out_dir>]
```

The patch is applied in a fresh, offline container, with any edits to `tests/`, `benchmarks/` and `conftest.py` discarded. The evaluation then builds the patched module (`build_cmd`) and, holding the GPU lock, runs the visible tests, the hidden tests, and `bench_task.py --check` on the visible and the hidden shapes. A step that takes over 30 minutes fails with exit code 124 and ends the evaluation. `<out_dir>` gets a log per step, JUnit XML, the check results, `test_counts.json` and, written last, `status.txt` (one line `<step> <exit code>` per step), which therefore marks a finished evaluation. With `--base`, every test whose outcome differs from the baseline result is listed; a correct patch has none.

### Performance

```bash
python3 -m benchmark.evaluation.perf <task_id> <out_dir> <gpu> <rounds> <name>=<patch|none> ...
```

Every arm (e.g. `base=none`, `ref=<patch>`, `agent=<patch>`) gets its own offline container, built once (without the GPU lock) and warmed once untimed. Each round then runs `bench_task.py` on the visible and the hidden shapes for every arm, rotating the arm order. Timing uses CUDA events with a cold L2 cache. During the rounds the SM clock is locked at the GPU's default applications clock (`--sm-clock` to choose another, `--no-lock-clocks` to skip, `--nvsmi` for the command); the memory clock cannot be locked on H100, so it is only checked. Clocks, power and throttling are sampled every 500 ms into `clocks_log.csv`.

`summary.txt` gives, per shape, the median over rounds of each arm's time, the spread across rounds and the speedup over the first arm, then the geometric mean, minimum and maximum speedup for the visible and the hidden shapes. It warns about power or thermal throttling and clocks below their targets.

Warm-ups and timed rounds hold the per-GPU lock (the same one the agents' tools and `evaluation.correctness` use), so `evaluation.perf` can run while agents are working on the same GPU. A build or `bench_task.py` call that exceeds its timeout aborts the evaluation; containers are removed and clocks reset.

## Agent experiment

### Design

The agent is [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), running on the GPU host; the model is queried from the host. The agent's commands run in an offline container **without a GPU**, where it can read, edit and compile the code but not run it. Code reaches the GPU only through the arm's tools, implemented in `agent/gpu_tools.py`. When the agent calls one, the host compiles the agent's tree in its container (`build_cmd`), waits for the GPU lock, and runs a fixed command in a temporary GPU worker container that mounts the agent's workspace and compiled kernels. Only workers for `profile` get access to the GPU performance counters, so an agent cannot obtain feedback its arm does not provide.

Because builds run in the agents' own containers, several agents can run at once: they compile in parallel on the CPU cores while their GPU work is queued.

### Arms

| arm | tools |
|---|---|
| `correctness` | `run_tests`: the visible tests, pass/fail and errors, timings removed |
| `timing` | + `bench`: median GPU time per shape, on the visible shapes or the agent's own |
| `ncu-select` | + `profile`: Nsight Compute on one kernel launch; the agent picks sections or metrics |
| `ncu-full` | + `profile`, always with every section |
| `ncu-summary` | + `profile`, with every section, summarized by the same model before the agent sees it |

The agent's prompt is the task's `TASK.md`, the arm's tools and the step budget, inside our templates (`agent/prompt.yaml`).

### Setup

On the GPU host:

```bash
python3 -m venv ~/mswea && ~/mswea/bin/pip install mini-swe-agent==2.4.6 pyyaml mcp  # litellm needs mcp at run time
export OPENAI_API_KEY=...       # e.g. in ~/.bashrc
```

The host must restrict GPU performance counters to admins, so that code the agent runs through `run_tests` or `bench` cannot profile itself. `agent.run_agent` checks this (`RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`) and refuses to start otherwise (`--no-profiling-check` skips the check, for pilots only). To set it:

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=1' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u
sudo reboot
```

### Run agents

```bash
~/mswea/bin/python -m agent.run_agents <task_id> <gpu> <runs_per_arm> [out_root] [options] [-- run_agent options]
~/mswea/bin/python -m agent.run_agents c3f7334d4 0 3 ~/runs --parallel 3 -- --model openai/gpt-6.1-sol --reasoning-effort medium
```

Runs start in alternating arm order (`correctness-1`, `timing-1`, ..., `correctness-2`, ...) so that no arm runs all its attempts first. `--arms` selects arms; `--parallel N` runs N agents at a time, each compiling with cores/N jobs. Options after `--` go to `agent.run_agent`: `--model` (default `openai/gpt-6.1-sol`), `--reasoning-effort`, `--step-limit` (default 150). A run that already has `meta.json` is skipped, so the command can be restarted.

Each run directory `<out_root>/<task>/<arm>-<k>/` holds:

| file | content |
|---|---|
| `trajectory.json` | mini-swe-agent's trajectory |
| `steps/NNN.patch` | the code after step NNN, whenever it changed |
| `passed/NNN.patch` | the code whenever `run_tests` passed |
| `final.patch` | the code when the run ended |
| `scored.patch` | what is evaluated: `final.patch` if the agent submitted, otherwise the last `passed/` snapshot (empty if the tests never passed) |
| `tools.jsonl` | one line per tool call: compile, GPU-queue and GPU seconds |
| `meta.json` | model, steps, tokens, cost, wall time, exit status, tool calls, and any mention of profilers or GPU timing APIs |

### Evaluate runs

```bash
python3 -m agent.eval_runs <task_id> <runs_dir> <eval_dir> [gpu] [rounds]
python3 -m agent.eval_runs c3f7334d4 ~/runs/c3f7334d4 ~/evals/c3f7334d4 0 5
```

This evaluates the correctness of every run's `scored.patch` against the baseline, then times the baseline, the reference and every correct run in one `evaluation.perf`, and writes `summary.md` and `runs.csv`: one row per run, then the correct rate, median speedups and fast_1 (correct and faster than the baseline) per arm. Finished evaluations are kept, so it can be restarted; an interrupted one is redone, and the timing is always rerun. A result that could not be compared with the baseline (e.g. one from another device) counts as incorrect. It accepts the clock options of `evaluation.perf`.
