"""Correctness of one patch in a fresh, offline container: visible tests, hidden
tests (eval/test_hidden_*.py) and bench_task.py --check on the visible and
hidden shapes. <out_dir> gets JUnit XML, check JSON, a log per step,
test_counts.json and, last, status.txt ("<step> <exit code>" per step), so
status.txt exists only for a finished evaluation.

The patched module is built first, without the GPU lock; the steps that run on
the GPU then hold it, like agents' GPU commands and perf.py, so they never
share the GPU. A step that exceeds STEP_TIMEOUT counts as failed (exit 124) and
ends the evaluation.

    python3 -m benchmark.evaluation.correctness <task_id> <patch|none> <out_dir>
        [gpu_index] [--base DIR]

--base, a baseline result from the same architecture, also lists every test
whose outcome differs from it (see test_counts.py).
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from benchmark.core import Container, Gpu, LocalHost, Task
from benchmark.evaluation import (COUNTS, STATUS, STEP_TIMEOUT, eval_mounts,
                                  require_local)

# Files a previous, possibly interrupted, evaluation may have left in <out>.
OUTPUTS = (STATUS, f"{STATUS}.partial", COUNTS,
           "visible_tests.xml", "hidden_tests.xml",
           "check_visible.json", "check_hidden.json")


class StepTimeout(Exception):
    pass


def run(task, gpu, patch, out, base=None, image=None):
    """Evaluate <patch> on <gpu> (of this host) into <out>; returns
    test_counts.py's exit code (1 if any test differs from <base>).

    image: if given, the container is committed as this image once the patch
    is built, before any test runs, so perf.py can time the same build."""
    require_local(gpu)
    task.check_gpu(gpu)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        (out / name).unlink(missing_ok=True)
    mounts, patch_arg = eval_mounts(task, out, patch)
    partial = out / f"{STATUS}.partial"
    partial.write_text("")
    hidden_dir = shlex.quote(task.config.hidden_test_dir)

    def step(name, cmd):
        timed_out = False
        with open(out / f"{name}.log", "w") as log:
            try:
                rc = gpu.host.docker("exec", eval_container, "bash", "-c", cmd,
                            stdout=log, stderr=subprocess.STDOUT,
                            check=False, timeout=STEP_TIMEOUT).returncode
            except subprocess.TimeoutExpired:
                rc, timed_out = 124, True
                log.write(f"\n{name}: timed out after {STEP_TIMEOUT} s\n")
        with open(partial, "a") as f:
            f.write(f"{name} {rc}\n")
        print(f"{name}: exit {rc}" + (" (timed out)" if timed_out else ""),
              flush=True)
        if timed_out:
            raise StepTimeout(name)
        return rc

    eval_container = f"correct-{task.id}-{out.name}-{os.getpid()}"
    gpu.host.docker("run", "-d", "--name", eval_container,
                    "--network", "none", *gpu.docker_args(),
                    *mounts, "-w", Container.REPO_DIR,
                    task.warmed_image(gpu), "sleep", "infinity",
           stdout=subprocess.DEVNULL)
    try:
        prepare = (f"bash {Container.EVAL_BIN}/prepare.sh {patch_arg} "
                   f"{Container.EVAL_OUT}")
        if (step("prepare", prepare) == 0
                and step("build", task.config.build_cmd) == 0):
            if image:
                gpu.host.docker("commit", eval_container, image,
                                stdout=subprocess.DEVNULL)
            # A failed copy shows up as a failing hidden_tests step.
            gpu.host.docker("exec", eval_container, "bash", "-c",
                   f"cp {Container.EVAL_TASK}/test_hidden_*.py {hidden_dir}/",
                   check=False)
            check = f"python {Container.BENCH_SCRIPT} --check --repeat-ms 20"
            with gpu.lock():
                step("visible_tests",
                     f"pytest -q {shlex.join(task.config.visible_tests)} "
                     f"--junitxml={Container.EVAL_OUT}/visible_tests.xml")
                step("hidden_tests",
                     f"pytest -q {hidden_dir}/test_hidden_*.py "
                     f"--junitxml={Container.EVAL_OUT}/hidden_tests.xml")
                step("check_visible",
                     f"{check} --json {Container.EVAL_OUT}/check_visible.json")
                step("check_hidden",
                     f"{check} --shapes "
                     f"{Container.EVAL_TASK}/hidden_shapes.json "
                     f"--json {Container.EVAL_OUT}/check_hidden.json")
    except StepTimeout:
        pass  # removing the container below stops the hung step
    finally:
        gpu.host.docker("rm", "-f", eval_container, capture_output=True,
                        check=False)

    print(f"== {partial.name}\n{partial.read_text()}== test outcomes",
          flush=True)
    counts = [sys.executable, "-m", "benchmark.evaluation.test_counts", out,
              *(["--base", base] if base else [])]
    rc = subprocess.run(counts).returncode
    partial.rename(out / STATUS)  # marks the evaluation finished
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("patch", help="patch file, or none for the baseline")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("gpu", nargs="?", default="0")
    ap.add_argument("--base", type=Path,
                    help="baseline result dir to compare every test against")
    a = ap.parse_args()
    gpu = Gpu(LocalHost(), a.gpu)
    sys.exit(run(Task(a.task_id), gpu, a.patch, a.out_dir, a.base))


if __name__ == "__main__":
    main()
