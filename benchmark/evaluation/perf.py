"""Interleaved timing of two or more arms (baseline, reference, agent patches)
on one GPU. Each arm gets its own offline container, built and warmed once
untimed; each round then runs bench_task.py on the visible and hidden shapes
for every arm, rotating the arm order. Results:
<out_dir>/<name>/r<k>_{visible,hidden}.json and summary.txt
(summarize_perf.py).

    python3 -m benchmark.evaluation.perf <task_id> <out_dir> <gpu_index>
        <rounds> <name>=<patch|none> ...

The SM clock is locked (-lgc) for the rounds and reset afterwards, by default
at SUSTAINED_SM_CLOCK for the GPU's model, else at its default applications
clock. The memory clock cannot be fixed at
run time on H100 (-lmc is unsupported and exits 0 anyway; -lmcd needs a driver
reload; -ac changes only the reported applications clock, measured: HBM stays
at 2619 MHz under load either way), so it is checked against the default
applications memory clock instead. clocks_log.csv samples clocks, power,
temperature and throttle reasons every 500 ms during the rounds; the summary
flags power or thermal throttling and SM or memory clocks below their targets.

Each arm's module is built without the GPU lock; its warm-up and the timed
rounds hold the lock, which agents' GPU commands take too. A build or bench
call that exceeds its timeout aborts the evaluation (containers removed, clocks
reset).
"""

import argparse
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

from benchmark.core import Container, Gpu, LocalHost, Task
from benchmark.evaluation import STEP_TIMEOUT, eval_mounts, require_local

BENCH = ["python", Container.BENCH_SCRIPT]
BENCH_TIMEOUT = 900   # seconds per bench_task.py call (normally < 60)


# SM clock (MHz) a GPU model holds under sustained full load. At its default
# applications clock (1980 MHz) an H100 SXM runs at 1830 MHz and, on long FP8
# tensor-core kernels, hits its 700 W power cap and drops to 1425 MHz,
# changing the clock between and within rounds; locked at 1590 MHz it stayed
# there under the same load (652 W at most, task 93affe19e).
SUSTAINED_SM_CLOCK = {"NVIDIA H100 80GB HBM3": "1590"}


def default_clock(gpu, kind):
    """The GPU's default applications clock of <kind> (graphics, memory)
    in MHz, or None if it has none."""
    try:
        return gpu.query(f"clocks.default_applications.{kind}")
    except subprocess.CalledProcessError:
        return None


def run(task, gpu, out, rounds, arms, *, built=None, lock_clocks=True,
        sm_clock=None, mem_clock=None, nvsmi="sudo nvidia-smi"):
    """Time <arms>, a list of (name, patch|"none"), on <gpu> (of this host)
    into <out>.

    built: {name: image} of arms already patched and built in that image
    (correctness.run's image); they start from it, so the build is a no-op.
    """
    built = built or {}
    require_local(gpu)
    task.check_gpu(gpu)
    docker = gpu.host.docker
    if len(arms) < 2:
        raise SystemExit("need at least two arms")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    nvsmi = shlex.split(nvsmi)
    # A kill (SIGTERM) runs the cleanup below too, so the clocks get reset.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    names = [name for name, _ in arms]
    containers, sampler, locked = [], None, False
    try:
        for name, patch in arms:
            c = f"perf-{task.id}-{name}-{os.getpid()}"
            mounts, patch_arg = eval_mounts(task, out, patch)
            (out / name).mkdir(exist_ok=True)
            docker("run", "-d", "--name", c, "--network", "none",
                   *gpu.docker_args(), *mounts,
                   "-w", Container.REPO_DIR,
                   built.get(name) or task.warmed_image(gpu),
                   "sleep", "infinity", stdout=subprocess.DEVNULL)
            containers.append(c)
            if name in built:
                # Already patched; the build below only confirms it.
                print(f"== {name}: build (from {built[name]})", flush=True)
            else:
                print(f"== {name}: prepare + build", flush=True)
                docker("exec", c, "bash", f"{Container.EVAL_BIN}/prepare.sh",
                       patch_arg, f"{Container.EVAL_OUT}/{name}",
                       timeout=STEP_TIMEOUT)
            with open(out / name / "build.log", "w") as log:
                docker("exec", c, "bash", "-c", task.config.build_cmd,
                       stdout=log, stderr=subprocess.STDOUT,
                       timeout=STEP_TIMEOUT)
            # One untimed pass loads the module and warms the GPU for this
            # arm.
            with gpu.lock(), \
                    open(out / name / "warmup.log", "w") as log:
                docker("exec", c, *BENCH, "--repeat-ms", "20",
                       stdout=log, stderr=subprocess.STDOUT,
                       timeout=BENCH_TIMEOUT)

        # Hold the GPU for the timed rounds: agents' dispatchers
        # (agent_env/dispatcher.py) take the same lock, so their GPU work waits
        # instead of overlapping the timing.
        with gpu.lock():
            # Lock the SM clock only around the timed rounds: the per-arm
            # builds above are CPU-bound.
            if lock_clocks:
                sm_clock = (sm_clock
                            or SUSTAINED_SM_CLOCK.get(gpu.query("name"))
                            or default_clock(gpu, "graphics"))
                mem_clock = mem_clock or default_clock(gpu, "memory")
                if not (str(sm_clock).isdigit()
                        and str(mem_clock).isdigit()):
                    raise SystemExit(
                        "no default applications clocks "
                        f"({sm_clock}, {mem_clock}); "
                        "pass --sm-clock and --mem-clock")
                locked = True
                gpu.lock_clocks(sm_clock, nvsmi)
                print(f"locked GPU {gpu.index} SM clock at {sm_clock} MHz; "
                      f"expecting memory at {mem_clock} MHz", flush=True)
                (out / "clocks.txt").write_text(
                    f"sm_lock_mhz={sm_clock}\nmem_lock_mhz={mem_clock}\n")
            else:
                print(f"GPU {gpu.index} clocks NOT locked (--no-lock-clocks)",
                      flush=True)
                (out / "clocks.txt").write_text(
                    "sm_lock_mhz=none\nmem_lock_mhz=none\n")

            # Newer drivers renamed clocks_throttle_reasons to
            # clocks_event_reasons.
            reasons = "clocks_event_reasons.active"
            try:
                gpu.query(reasons)
            except subprocess.CalledProcessError:
                reasons = "clocks_throttle_reasons.active"
            with open(out / "clocks_log.csv", "w") as log:
                sampler = gpu.host.popen(
                    gpu.smi("-lms", "500", "--format=csv,noheader,nounits",
                            "--query-gpu=timestamp,clocks.sm,clocks.mem,"
                            "clocks.max.memory,power.draw,"
                            f"temperature.gpu,{reasons}"), stdout=log)

            for r in range(1, rounds + 1):
                for i in range(len(arms)):
                    k = (i + r - 1) % len(arms)
                    name, c = names[k], containers[k]
                    print(f"== round {r}/{rounds}: {name}", flush=True)
                    result = f"{Container.EVAL_OUT}/{name}/r{r}"
                    docker("exec", c, *BENCH,
                           "--json", f"{result}_visible.json",
                           stdout=subprocess.DEVNULL, timeout=BENCH_TIMEOUT)
                    docker("exec", c, *BENCH, "--shapes",
                           f"{Container.EVAL_TASK}/hidden_shapes.json",
                           "--json", f"{result}_hidden.json",
                           stdout=subprocess.DEVNULL, timeout=BENCH_TIMEOUT)
    finally:
        if sampler:
            sampler.terminate()
            sampler.wait()
        for c in containers:
            docker("rm", "-f", c, capture_output=True, check=False)
        if locked and not gpu.reset_clocks(nvsmi):
            print(f"WARNING: failed to reset GPU {gpu.index} clocks",
                  file=sys.stderr)

    summary = subprocess.run(
        [sys.executable, "-m", "benchmark.evaluation.summarize_perf", out,
         *names],
        capture_output=True, text=True)
    print(summary.stdout, end="", flush=True)
    (out / "summary.txt").write_text(summary.stdout)
    if summary.returncode:
        raise SystemExit(summary.stderr)


def add_clock_args(ap):
    ap.add_argument("--sm-clock",
                    help="SM clock (MHz) to lock to (default: "
                         "SUSTAINED_SM_CLOCK for the GPU model, else the "
                         "default applications clock)")
    ap.add_argument("--mem-clock",
                    help="expected memory clock (MHz) "
                         "(default: the default applications clock)")
    ap.add_argument("--lock-clocks", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="lock the SM clock for the rounds "
                         "(--no-lock-clocks e.g. without root)")
    ap.add_argument("--nvsmi", default="sudo nvidia-smi",
                    help="command that locks and resets clocks")


def clock_kwargs(a):
    return {"lock_clocks": a.lock_clocks, "sm_clock": a.sm_clock,
            "mem_clock": a.mem_clock, "nvsmi": a.nvsmi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("gpu")
    ap.add_argument("rounds", type=int)
    ap.add_argument("arms", nargs="+", metavar="name=patch",
                    help="patch file, or none for the baseline")
    add_clock_args(ap)
    a = ap.parse_args()
    if any("=" not in arm for arm in a.arms):
        ap.error("arms are name=patch (or name=none)")
    arms = [tuple(arm.split("=", 1)) for arm in a.arms]
    gpu = Gpu(LocalHost(), a.gpu)
    run(Task(a.task_id), gpu, a.out_dir, a.rounds, arms,
        **clock_kwargs(a))


if __name__ == "__main__":
    main()
