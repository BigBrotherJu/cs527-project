"""Evaluate every agent run of a task: correctness of each run's final.patch
against the baseline, then one interleaved perf eval of the baseline, the
reference and every correct run, then a summary table.

    python3 -m benchmark.evaluation.runs <task_id> <runs_dir> <eval_dir>
        [gpu_index] [rounds] [clock options, see perf.py]
    e.g. python3 -m benchmark.evaluation.runs c3f7334d4 ~/runs/c3f7334d4
        ~/evals/c3f7334d4 0 5

<runs_dir> holds one directory per agent run with its final.patch and
meta.json (e.g. from agents/mini_swe_agent). <eval_dir> gets base/ and <run>/
(correctness.py), perf/ (perf.py), and summary.md / runs.csv
(summarize_runs.py).
Evaluations that finished (status.txt exists) are kept, so the script can be
restarted; an interrupted one is redone, and perf is always rerun. Perf times
each patch's build from its correctness evaluation (committed as a temporary
image, removed at the end) instead of building it again. A run is
correct when every step in its status.txt passed and every test has the same
outcome as in the baseline.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from benchmark.core import Gpu, LocalHost, Task
from benchmark.evaluation import STATUS, correctness, perf, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("gpu", nargs="?", default="0")
    ap.add_argument("rounds", nargs="?", type=int, default=5)
    perf.add_clock_args(ap)
    a = ap.parse_args()
    gpu = Gpu(LocalHost(), a.gpu)
    task = Task(a.task_id)
    task.check_gpu(gpu)  # before evaluating anything
    eval_dir = a.eval_dir.resolve()
    eval_dir.mkdir(parents=True, exist_ok=True)

    # correctness.run commits each patch's build as an image; perf times
    # that build instead of building it again. The tag names <eval_dir>, so
    # another evaluation's leftover image is never taken for this one's.
    tag = hashlib.sha1(str(eval_dir).encode()).hexdigest()[:8]

    def image(name):
        return f"{task.image_name}:eval-{tag}-{name}"

    base = eval_dir / "base"
    if not (base / STATUS).exists():
        correctness.run(task, gpu, "none", base, image=image("base"))

    timed = [("base", "none"), ("ref", str(task.ref_patch))]
    for meta in sorted(a.runs_dir.glob("*/meta.json")):
        run = meta.parent
        error = json.loads(meta.read_text()).get("error")
        if error:
            # The run failed (meta.json's error): its patch, if any, is not
            # the agent's outcome.
            print(f"== {run.name}: failed ({error}), skipping", flush=True)
            continue
        patch = run / "final.patch"
        if not patch.exists() or patch.stat().st_size == 0:
            print(f"== {run.name}: no change, skipping", flush=True)
            continue
        result = eval_dir / run.name
        if not (result / STATUS).exists():
            print(f"== {run.name}: correctness", flush=True)
            correctness.run(task, gpu, patch, result, base,
                            image=image(run.name))
        if verdict(result) == "correct":
            timed.append((run.name, str(patch)))
        else:
            print(f"== {run.name}: incorrect, left out of perf", flush=True)
            gpu.host.docker("rmi", image(run.name), capture_output=True,
                            check=False)

    print(f"== perf: {len(timed)} arms", flush=True)
    shutil.rmtree(eval_dir / "perf", ignore_errors=True)
    # An arm whose image is gone (e.g. its correctness ran in an earlier,
    # interrupted invocation) is patched and built again.
    built = {name: image(name) for name, _ in timed
             if gpu.host.docker("image", "inspect", image(name),
                                capture_output=True,
                                check=False).returncode == 0}
    try:
        perf.run(task, gpu, eval_dir / "perf", a.rounds, timed, built=built,
                 **perf.clock_kwargs(a))
    finally:
        for name, _ in timed:
            gpu.host.docker("rmi", image(name), capture_output=True,
                            check=False)

    summary = subprocess.run(
        [sys.executable, "-m", "benchmark.evaluation.summarize_runs",
         a.runs_dir, eval_dir],
        capture_output=True, text=True)
    print(summary.stdout, end="")
    (eval_dir / "summary.md").write_text(summary.stdout)
    if summary.returncode:
        raise SystemExit(summary.stderr)


if __name__ == "__main__":
    main()
