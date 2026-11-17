"""Evaluate every agent run of a task: correctness of each run's scored.patch
against the baseline, then one interleaved perf eval of the baseline, the
reference and every correct run, then a summary table.

    python3 -m agent.eval_runs <task_id> <runs_dir> <eval_dir> [gpu_index]
        [rounds] [clock options, see benchmark/evaluation/perf.py]
    e.g. python3 -m agent.eval_runs c3f7334d4 ~/runs/c3f7334d4
        ~/evals/c3f7334d4 0 5

<runs_dir> holds run_agent.py outputs (<arm>-<k>/meta.json, scored.patch).
<eval_dir> gets base/ and <arm>-<k>/ (evaluation/correctness.py), perf/
(evaluation/perf.py), and summary.md / runs.csv (summarize_runs.py).
Evaluations that finished (status.txt exists) are kept, so the script can be
restarted; an interrupted one is redone, and perf is always rerun. A run is
correct when every step in its status.txt passed and every test has the same
outcome as in the baseline.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from benchmark.evaluation import correctness, perf
from benchmark.task import ROOT, load_task


def is_correct(result):
    """Whether a correctness.py result dir shows a correct patch."""
    status, counts = result / "status.txt", result / "test_counts.json"
    if not status.exists() or not counts.exists():
        return False
    if any(line.split()[1] != "0" for line in status.read_text().splitlines()):
        return False
    differs = json.loads(counts.read_text()).get("differs_from_base")
    if differs is None:
        # test_counts.py refused the comparison (e.g. another device): the
        # test outcomes were never checked.
        return False
    return not any(differs.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("runs_dir", type=Path)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("gpu", nargs="?", default="0")
    ap.add_argument("rounds", nargs="?", type=int, default=5)
    perf.add_clock_args(ap)
    a = ap.parse_args()
    task = load_task(a.task_id, a.gpu)
    eval_dir = a.eval_dir.resolve()
    eval_dir.mkdir(parents=True, exist_ok=True)

    base = eval_dir / "base"
    if not (base / "status.txt").exists():
        correctness.run(task, "none", base)

    arms = [("base", "none"), ("ref", str(task.dir / "eval" / "ref.patch"))]
    for meta in sorted(a.runs_dir.glob("*/meta.json")):
        run = meta.parent
        patch = run / "scored.patch"
        if not patch.exists() or patch.stat().st_size == 0:
            print(f"== {run.name}: empty scored patch (tests never passed, "
                  "or passed only on unchanged code), "
                  "skipping", flush=True)
            continue
        result = eval_dir / run.name
        if not (result / "status.txt").exists():
            print(f"== {run.name}: correctness", flush=True)
            correctness.run(task, patch, result, base)
        if is_correct(result):
            arms.append((run.name, str(patch)))
        else:
            print(f"== {run.name}: incorrect, left out of perf", flush=True)

    print(f"== perf: {len(arms)} arms", flush=True)
    shutil.rmtree(eval_dir / "perf", ignore_errors=True)
    perf.run(task, eval_dir / "perf", a.rounds, arms,
             **perf.clock_kwargs(a))

    summary = subprocess.run([sys.executable, "-m", "agent.summarize_runs",
                              a.runs_dir, eval_dir],
                             cwd=ROOT, capture_output=True, text=True)
    print(summary.stdout, end="")
    (eval_dir / "summary.md").write_text(summary.stdout)
    if summary.returncode:
        raise SystemExit(summary.stderr)


if __name__ == "__main__":
    main()
