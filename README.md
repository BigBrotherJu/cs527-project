# RealFlashInferBench

*(Working name.)* A benchmark of real-world GPU kernel optimization tasks taken from [FlashInfer](https://github.com/flashinfer-ai/flashinfer).

<!-- , and an experiment on how much profiler feedback helps a coding agent solve them. -->

It is unrelated to FlashInfer's own [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench), which asks models to write kernels from specifications.

Each task is a performance commit merged into FlashInfer. The agent starts from the commit's parent, is told the hotspot and the bottleneck, and has to make the kernel faster without breaking it; the upstream commit serves as the reference solution.

**Status:** five tasks, all validated on H100 (SM90): `c3f7334d4` (MoE BGMV expand, narrow W loads), `7d4d764fe` (MoE BGMV shrink at decode batch sizes; reference speedup about 1.83x on the visible and 2.71x on the hidden shapes, gained only on the decode shapes), `93affe19e` (softmax / GMMA overlap in the SM90 FP8 warp-specialized fmha_v2 prefill; reference speedup about 1.21x on the visible and 1.14x on the hidden shapes), `72e5c3ab6` (NVFP4 KV dequantization in the FA2 prefill kernel without a native FP4 conversion; reference speedup about 2.22x on the visible and 2.19x on the hidden shapes) and `a4c17d77a` (NVFP4 KV tiles repacked to 16 bits in the same kernel, which starts from `72e5c3ab6`'s solution; reference speedup about 1.97x on the visible and 1.86x on the hidden shapes, gained on prefill only). The reference speedups of `c3f7334d4` and `7d4d764fe` were measured before `evaluation.perf` locked the SM clock at 1590 MHz on H100: the lock was then at the default applications clock (1980 MHz), under which the GPU ran at 1830 MHz. They have not been re-measured.

## Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Task format](#task-format)
- [Benchmark](#benchmark)
- [Running agents](#running-agents)

## Overview

**Tasks.** A task consists of:

1. **an environment**: a Docker image with the parent of the upstream commit, its dependencies, and the kernels compiled in advance (agents and evaluation run offline);
2. **visible components**: a prompt that names the hotspot and the bottleneck, the existing FlashInfer tests that reach the kernel, and a micro-benchmark with the shapes of the repository's own benchmark;
3. **hidden components**, used only in evaluation: additional tests and benchmark shapes that differ from the visible ones;
4. **a reference solution**: the upstream commit.

**Evaluation.** A patch is correct if it passes the visible and hidden tests, matches a PyTorch reference on the visible and hidden shapes, and leaves every test with the same outcome as the unmodified code (so no test can pass by being skipped). Its performance is the speedup over the unmodified code, measured in interleaved rounds with a locked SM clock.

**Agent environment.** The benchmark also provides the environment an agent works in (`benchmark/agent_env/`): the agent edits and compiles in a container without a GPU and builds and runs anything that needs the GPU (tests, benchmarks, profilers) with a `buildrun` command, so several agents can share one GPU. A reference agent (`agents/mini_swe_agent/`) runs [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) in it. Any other agent works too, in this environment or not: the benchmark only needs its final patch (see [Bring your own agent](#bring-your-own-agent)).

## Requirements

- A Linux machine with an NVIDIA GPU of an architecture the task supports. It has to be a VM or bare metal, not a container: the scripts start their own containers, some with the GPU performance counters.
- Docker with the NVIDIA Container Toolkit. The scripts call plain `docker` (mini-swe-agent cannot use `sudo docker`), so add yourself to the docker group once and log in again: `sudo usermod -aG docker $USER`.
- Python 3.11 or newer on the host.
- Passwordless `sudo`: the work directories that agents' containers write belong to root and are removed with `sudo rm`, and timing locks the SM clock with `sudo nvidia-smi` (or pass `--no-lock-clocks`).
- For running agents only: mini-swe-agent and a model API key (see [Setup](#setup)).

The commands are Python modules, run with `python3 -m`: from this directory, or from anywhere once the project is installed with pip, editable from a clone of this repository (`pip install -e .`) or from git (`pip install 'git+<repository url>@<tag>'`). The tasks and the files the scripts mount into containers are installed with the code.

## Quick start

Build the task image, then evaluate the unmodified code and the reference solution on GPU 0:

```bash
python3 -m benchmark.image.build c3f7334d4 0

R=benchmark/tasks/c3f7334d4/eval/ref.patch
python3 -m benchmark.evaluation.correctness c3f7334d4 none local-results/base 0
python3 -m benchmark.evaluation.correctness c3f7334d4 $R local-results/ref 0 --base local-results/base
python3 -m benchmark.evaluation.perf c3f7334d4 local-results/perf 0 5 base=none ref=$R
```

The reference should be correct with the same test outcomes as the base, and `local-results/perf/summary.txt` should show its speedup (about 1.30x on the visible and 1.68x on the hidden shapes on H100, measured with the SM clock at 1830 MHz before the 1590 MHz lock; see Status).

## Repository layout

`agents/` uses `benchmark/`, never the other way round.

```
benchmark/                     tasks and their evaluation; any patch can be scored
  tasks/<id>/                  one directory per task (see Task format)
  core.py                      Task (reads task.toml), Gpu (a GPU and its lock), Host
                               (a machine that runs docker, here or over ssh),
                               Container (paths inside)
  image/                       building task images
    Dockerfile                 the task image: the parent commit on its CI image
    build.py                   docker build + warm-up on a GPU + docker commit
  evaluation/                  evaluating patches
    correctness.py             tests and reference checks for one patch
    perf.py                    interleaved, clock-locked timing of several patches
    test_counts.py             per-test outcomes, compared with the baseline
    summarize_perf.py          speedups and clock report from perf's rounds
    runs.py                    evaluates every agent run of a task
    summarize_runs.py          per-run and per-label tables
    container/prepare.sh       applies a patch inside an evaluation container
  agent_env/                   the environment an agent works in
    workspace.py               a run's work directories, dispatcher and container setup
    dispatcher.py              runs `buildrun` commands in GPU workers
    bin/buildrun               the `buildrun` command, in the agent's container
    bin/no-gpu                 placeholder for pytest, ncu and nsys without a GPU
agents/                        reference agents, built on benchmark/agent_env
  mini_swe_agent/
    run.py                     one mini-swe-agent run (also a function, run_agent())
    run_many.py                several runs of a task, in parallel
    config.yaml                mini-swe-agent's config: templates, model, limits
docs/adding-a-task.md          how to choose, write and validate a new task
pyproject.toml                 the package: benchmark and agents, with the tasks as package data
local-results/                 results kept locally (not in git)
```

## Task format

Each task is a directory `benchmark/tasks/<id>/`, named after the short hash of its upstream commit. To add one, follow [docs/adding-a-task.md](docs/adding-a-task.md), which explains the choices behind these files (upstream change, prompt, benchmark, shapes, hidden tests) and how to validate a task.

```
task.toml        the task's configuration (below)
task/            files the agent sees, at /task in the image: TASK.md (the
                 prompt), bench_task.py (the micro-benchmark), shapes.json
                 (the visible benchmark shapes)
eval/            evaluation only: ref.patch (the upstream diff), test_hidden_*.py
                 (hidden tests), hidden_shapes.json (hidden benchmark shapes)
```

`task.toml` fields (comments in it explain only what is specific to that task). Their one schema is the `TaskConfig` dataclass in `benchmark/core.py`: a task.toml with a missing or unknown field, or a short `ref_commit`, is refused when the task is loaded.

| field | meaning | used by |
|---|---|---|
| `title`, `upstream_pr` | name of the task and link to the upstream PR | documentation |
| `pr_created_at`, `pr_merged_at` | when the upstream PR was opened and merged (UTC). The code was public from the first, so a model whose training cutoff falls after it may have seen the solution | documentation, task selection |
| `ref_commit` | the upstream commit that made the optimization (full hash). Its diff is the reference solution; the task image holds its parent, the code the agent starts from | `image.build` |
| `ci_image` | the image the task image is built on: the FlashInfer CI image that `ci/docker-tags.yml` names at the parent commit, pinned by digest | `image.build` |
| `supported_sm` | GPU architectures the task runs on: those its tests cover. Elsewhere the tests skip themselves, so a patch could not be judged | every script that uses a GPU, via `core.Task.check_gpu` |
| `visible_tests` | tests that reach the kernel: upstream ones, or the task's own under `/task` when the upstream files would compile unrelated modules. The agent's `run_tests` and the correctness evaluation run them; the image build runs them once, then `bench_task.py`, so compiled JIT modules and cubins are in the image | `image.build`, `evaluation.correctness`, `run_tests` |
| `hidden_test_dir` | directory of the repository into which evaluation copies the hidden tests, next to the visible ones so both run under the same `conftest.py` | `evaluation.correctness` |
| `build_cmd` | compiles the JIT module of the task's kernel. It runs in the agent's GPU-less container before each `buildrun` command, and in evaluation before the GPU steps, so the GPU work only loads the module | the `buildrun` command, `evaluation.correctness`, `evaluation.perf` |
| `max_jobs` | how many compile jobs `build_cmd` can keep busy: its compile units that take long. More jobs than that leave cores idle, so it sets how many agents share a machine's cores | the agent's builds (`MAX_JOBS`), `run_many` (agents at a time: cores / `max_jobs`) |
| `profile.kernel` | `ncu -k` regex: the kernels the task is about, for profiling tools | profiling tools, e.g. an experiment's `profile` command |
| `profile.shape` | shape in `task/shapes.json` to profile when none is named | profiling tools |

`task/bench_task.py` is the task's micro-benchmark. The image build and evaluation run it too, so every task's script has the same interface:

- `python bench_task.py` times the shapes of `shapes.json` next to it and prints a table; `--shapes FILE` times those of another file (evaluation passes `eval/hidden_shapes.json`), and `--shape NAME` only the shape of that name in the file (profiling tools use it to run a single shape). A shapes file is `{"defaults": {...}, "shapes": [{"name": ..., ...}]}`: each shape's fields override the defaults, and `name` identifies the shape in results.
- `--check` also compares each shape's result with a reference, before and after the timed calls (so a kernel cannot skip work on repeated calls), and exits non-zero if any differs: this is the shape-level correctness check of `evaluation.correctness`.
- `--json FILE` writes `{"device": <GPU name>, "results": [{"name": ..., "median_us": ..., ...}]}`. Evaluation reads `device` (results from different devices are never compared) and each result's `name` and `median_us`.
- `--repeat-ms N` sets how long each shape is timed, in milliseconds; evaluation shortens it for warm-ups and checks.

## Benchmark

### Architectures

Images are per GPU architecture, `kernel-task/<id>:sm<arch>` (`sm90` on H100), because the compiled kernels in an image serve only the architecture they were built on. Build a task once on each architecture you need. Results (baseline, reference and agent alike) hold for one architecture and are never mixed across architectures; the summaries refuse results from different devices. `c3f7334d4` and `7d4d764fe` have been validated on SM90 only; their SM10x path is wired up but untested. `93affe19e`, `72e5c3ab6` and `a4c17d77a` support only SM90.

### Build a task image

```bash
python3 -m benchmark.image.build <task_id> [gpu]
```

This builds `kernel-task/<id>:base` from `ci_image` (no GPU needed), then runs the visible tests and `bench_task.py` once on the GPU so that the JIT modules are compiled and the cubins downloaded, and commits the result as `kernel-task/<id>:sm<arch>`. It takes about 15 minutes for `c3f7334d4`. Before the warm-up, FlashInfer's AOT module directory (`flashinfer/data/aot`) is replaced by an empty file: newer upstream `tests/attention/conftest.py` links prebuilt modules into it, and a module found there is loaded as is, so later kernel edits (the agent's, or a patch under evaluation) would be silently ignored.

### Correctness

```bash
python3 -m benchmark.evaluation.correctness <task_id> <patch|none> <out_dir> [gpu] [--base <base_out_dir>]
```

The patch is applied in a fresh, offline container, with any edits to `tests/`, `benchmarks/`, `conftest.py` and `flashinfer/testing/` (the timer `bench_task.py` measures with) discarded. The evaluation then builds the patched module (`build_cmd`) and, holding the GPU lock, runs the visible tests, the hidden tests, and `bench_task.py --check` on the visible and the hidden shapes. A step that takes over 30 minutes fails with exit code 124 and ends the evaluation. `<out_dir>` gets a log per step, JUnit XML, the check results, `test_counts.json` and, written last, `status.txt` (one line `<step> <exit code>` per step), which therefore marks a finished evaluation. With `--base`, every test whose outcome differs from the baseline result is listed; a correct patch has none.

### Performance

```bash
python3 -m benchmark.evaluation.perf <task_id> <out_dir> <gpu> <rounds> <name>=<patch|none> ...
```

Every arm (e.g. `base=none`, `ref=<patch>`, `agent=<patch>`) gets its own offline container, built once (without the GPU lock) and warmed once untimed. Each round then runs `bench_task.py` on the visible and the hidden shapes for every arm, rotating the arm order. Timing uses CUDA events with a cold L2 cache. During the rounds the SM clock is locked at a clock the GPU holds under sustained load (1590 MHz on H100, `SUSTAINED_SM_CLOCK` in `perf.py`; otherwise the GPU's default applications clock; `--sm-clock` to choose another, `--no-lock-clocks` to skip, `--nvsmi` for the command); the memory clock cannot be locked on H100, so it is only checked. Clocks, power and throttling are sampled every 500 ms into `clocks_log.csv`.

`summary.txt` gives, per shape, the median over rounds of each arm's time, the spread across rounds and the speedup over the first arm, then the geometric mean, minimum and maximum speedup for the visible and the hidden shapes. It warns about power or thermal throttling and clocks below their targets.

Warm-ups and timed rounds hold the per-GPU lock (the same one the agents' `buildrun` commands and `evaluation.correctness` use), so `evaluation.perf` can run while agents are working on the same GPU. A build or `bench_task.py` call that exceeds its timeout aborts the evaluation; containers are removed and clocks reset.

## Running agents

### The agent environment

An agent's commands run in an offline CPU container **without a GPU**, started from the task image, where it reads, edits and compiles the code. Its root filesystem is read-only: only the work directories (repository, JIT cache, `/scratch`) and a tmpfs at `/tmp` are writable, so the agent cannot change anything (installed packages, the system) that the GPU workers would not see and evaluation, which applies only the repository's diff, would not count. To run anything on the GPU it prefixes the command with `buildrun`, e.g. `buildrun pytest tests/...`, `buildrun python /task/bench_task.py` or `buildrun ncu ...`:

1. The `buildrun` client (`benchmark/agent_env/bin/buildrun`) builds the agent's tree in the CPU container (`build_cmd`).
2. It sends the command over a Unix socket to the run's dispatcher (`benchmark/agent_env/dispatcher.py`), a thread of the agent's runner on the host.
3. The dispatcher waits for the GPU's lock, runs the command in a temporary GPU worker container that mounts the run's work directories (repository, JIT cache, `/scratch`) and `/task`, and returns its output and exit code. Workers have no network and get the GPU performance counters, so profilers work.

A `buildrun` command may spend 30 minutes building and 30 minutes on the GPU (`Dispatcher.BUILD_TIMEOUT` and `GPU_TIMEOUT` in `benchmark/agent_env/dispatcher.py`); the agent's shell gives each command two hours (`environment.timeout` in the agent's config), so a command that waits for the GPU behind others is not cut short.

Because builds run in the agents' own containers, several agents can run at once: they compile in parallel on the CPU cores while their GPU work is queued. `pytest`, `ncu` and `nsys` in the CPU container are placeholders that point the agent to `buildrun`, since tests there would only skip themselves.

A `Workspace` (`benchmark/agent_env/workspace.py`) sets all of this up for one run, whatever the agent: it fills the work directories from the image, starts the dispatcher with its policy (by default any command), gives the docker options, environment and PATH for the agent's container, and when the run ends writes `final.patch` (the repository's diff, which is what is evaluated) and removes the work directories. `buildrun_text()` is the prompt section that tells an agent how to use `buildrun`.

The work directories are host directories (`<run>/work/`, removed after the run unless `--keep-work`).

### Compiling on a separate machine

Rebuilding a kernel is CPU-bound and takes minutes, while a GPU command takes seconds, so the number of agents one GPU can serve is limited by CPU cores. The agents can therefore run on a separate CPU machine and send only their GPU work to the GPU machine: with `--gpu-host user@host ssh_key`, the dispatcher copies the run's work directories to the GPU machine with rsync before each `buildrun` command (only what changed, keeping modification times, so the GPU side finds the compiled modules up to date), runs the worker there over ssh, and copies the writable directories back (`RemoteHost` in `benchmark/core.py`). No shared filesystem is needed. The GPU's lock is taken on the GPU machine, where evaluation takes it too, so agents on any number of CPU machines and evaluation on the GPU machine all queue on one lock. `--gpu` names a GPU of the GPU machine, and its compute capability is read there.

Setup:

1. Both machines: Docker with your user in the docker group (as on a single machine), rsync, and passwordless `sudo` (the work directories belong to root, so rsync runs under sudo at both ends).
2. An ssh key on the CPU machine that logs in to the GPU machine, given as `--gpu-host`'s second value (every ssh gets it explicitly: rsync runs under sudo, so ssh would not find a key in your home directory by itself).
3. The task image on both machines: build it on the GPU machine (`benchmark.image.build`), then copy it, e.g. `docker save kernel-task/<id>:sm90 | ssh <cpu machine> docker load`.
4. Run the agents on the CPU machine with `--gpu-host user@host ssh_key` (after `--` for `run_many`), and evaluate on the GPU machine, after copying the run directories there.

### The reference agent

The reference agent is [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), running on the host in a `Workspace`; the model is queried from the host, and the agent's commands run with `docker exec` in the agent environment's container. Everything about mini-swe-agent (the agent's templates and step limit, the model and its arguments, the command timeout) is in one self-contained config, `agents/mini_swe_agent/config.yaml`; its model and environment templates are copied from mini-swe-agent's own `mini.yaml`, so mini's defaults do not change a run. Override it as mini does, with `-c`: another yaml file or `key=value`, e.g. `-c model.model_name=anthropic/claude-x -c model.model_kwargs.reasoning_effort=medium -c agent.step_limit=50`. The agent's prompt is the task's `TASK.md` and how to run on a GPU, inside those templates. Each run saves its merged config as `config.yaml`.

### Setup

On the host:

```bash
python3 -m venv ~/mswea && ~/mswea/bin/pip install -e '.[agent]'
export OPENAI_API_KEY=...       # e.g. in ~/.bashrc
```

This installs mini-swe-agent 2.4.6 (and `mcp`, which litellm needs at run time) together with this project, editable, so changes to the code take effect without reinstalling.

### Run agents

```bash
~/mswea/bin/python -m agents.mini_swe_agent.run_many <task_id> <gpu> <runs> [out_root] [options] [-- run options]
~/mswea/bin/python -m agents.mini_swe_agent.run_many c3f7334d4 0 3 ~/runs -- -c model.model_kwargs.reasoning_effort=medium
```

Each agent compiles with the task's `max_jobs` jobs, and cores / `max_jobs` agents run at a time; `--label` names the runs (`<label>-<k>`, default `agent`) and groups them in evaluation summaries. Options after `--` go to `agents.mini_swe_agent.run` (one run): `-c` specs for mini-swe-agent's config (see [The reference agent](#the-reference-agent)), `--keep-work`, and `--gpu-host user@host ssh_key` (see [Compiling on a separate machine](#compiling-on-a-separate-machine)). A run that already has `meta.json` is skipped, so the command can be restarted; one whose `meta.json` records an error is reported and skipped too (delete its directory to rerun it), and the command exits non-zero if any run it started failed.

Each run directory `<out_root>/<task>/<label>-<k>/` holds:

| file | content |
|---|---|
| `trajectory.json` | mini-swe-agent's trajectory |
| `steps/NNN.patch` | the code after step NNN, whenever it changed |
| `final.patch` | the code when the run ended: what is evaluated |
| `buildrun_calls.jsonl` | one line per `buildrun` command: the command, build, GPU-queue and GPU seconds, exit code |
| `meta.json` | label, model, steps, exit status, `error` (null, or what made the run fail, e.g. no image or a model API error), tokens, cost in dollars (`cost`, the sum of `agent_cost`, the model's calls for the agent, and `policy_cost`, what the dispatcher's policy spent itself, e.g. on model calls), wall time, exit status, GPU use (build, sync, queue and GPU seconds), the commit of this code, and any fields the dispatcher's policy adds (`Policy.metadata`; if that fails, `metadata_error` instead) |

Experiments can also start a run from Python with `agents.mini_swe_agent.run.run_agent()`, which takes the config, the dispatcher's policy, the task text and extra commands for the agent's PATH as arguments. An experiment can use it, for example, to restrict what the agent can run on the GPU.

### Evaluate runs

```bash
python3 -m benchmark.evaluation.runs <task_id> <runs_dir> <eval_dir> [gpu] [rounds]
python3 -m benchmark.evaluation.runs c3f7334d4 ~/runs/c3f7334d4 ~/evals/c3f7334d4 0 5
```

This works for the runs of any agent (each a directory with `final.patch` and a `meta.json` whose `label` groups it). It evaluates the correctness of every run's `final.patch` against the baseline, then times the baseline, the reference and every correct run in one `evaluation.perf`, and writes `summary.md` and `runs.csv`. A run whose `meta.json` records an error is not evaluated: it is counted as failed and left out of the rates (its cost still counts). The summary has one row per run (with its speedups, their minimum, and the number of shapes slower than the baseline, below `SLOWER` in `summarize_runs.py`), then the correct rate, median speedups, fast_1 (correct, faster than the baseline on the visible shapes, and slower on none) and the total and median cost per label, and last the total cost of all runs (each run's `cost` in `meta.json`). Finished evaluations are kept, so it can be restarted; an interrupted one is redone, and the timing is always rerun. The timing reuses each patch's build from its correctness evaluation (committed as a temporary image after the build, before any test runs, and removed at the end), so a patch is compiled once; the reference, which has no correctness evaluation here, is built for the timing. A result that could not be compared with the baseline (e.g. one from another device) counts as incorrect. It accepts the clock options of `evaluation.perf`.

### Bring your own agent

Any agent can work on a task: start a container from the task's warmed image (`kernel-task/<id>:sm<arch>`) with the GPU and without network, mount the task's `task/` directory at `/task`, give the agent `TASK.md`, and take `git diff` of `/workspace/flashinfer` when it is done. Score that patch with `benchmark.evaluation.correctness` and `benchmark.evaluation.perf`. To share a GPU between agents and compile without holding it, run the agent in a `Workspace` instead, as `agents/mini_swe_agent/run.py` does: an agent that runs on the host and executes commands in a container needs only the container's options, environment and PATH from it, and an agent that runs inside the container finds `buildrun` there.
