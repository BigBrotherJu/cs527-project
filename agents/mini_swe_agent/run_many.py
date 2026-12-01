"""Run <runs> agent attempts at a task on one GPU, --parallel at a time.

    python3 -m agents.mini_swe_agent.run_many <task_id> <gpu_index> <runs>
        [out_root] [options] [-- run.py options]
    e.g. ~/mswea/bin/python -m agents.mini_swe_agent.run_many c3f7334d4 0 3
        ~/runs
        --parallel 3 -- -c model.model_kwargs.reasoning_effort=medium

Runs land in <out_root>/<task_id>/<label>-<k> (log: <label>-<k>.log beside
it); a run that already has meta.json is skipped, so the script can be
restarted. Agents share the GPU through their dispatchers' per-GPU lock, so
their GPU work never overlaps; each builds with MAX_JOBS = cores / --parallel.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("task_id")
    ap.add_argument("gpu")
    ap.add_argument("runs", type=int)
    ap.add_argument("out_root", nargs="?", type=Path,
                    default=Path.home() / "runs")
    ap.add_argument("--label", default="agent",
                    help="names the runs (<label>-<k>) and groups them in "
                         "evaluation summaries")
    ap.add_argument("--parallel", type=int, default=1, help="agents at a time")
    ap.add_argument("--stagger", type=float, default=10,
                    help="seconds between starts")
    ap.add_argument("--python", default=sys.executable,
                    help="interpreter with mini-swe-agent installed")
    a = ap.parse_args(argv)
    out_dir = a.out_root.resolve() / a.task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    max_jobs = max(2, os.cpu_count() // a.parallel)

    running = {}  # name -> process

    def reap(until_below):
        while True:
            for name, p in list(running.items()):
                if p.poll() is not None:
                    print(f"== {name}: done (exit {p.returncode})", flush=True)
                    del running[name]
            if len(running) < until_below:
                return
            time.sleep(2)

    for k in range(1, a.runs + 1):
        name = f"{a.label}-{k}"
        out = out_dir / name
        if (out / "meta.json").exists():
            print(f"== {name}: done earlier, skipping", flush=True)
            continue
        if out.exists():
            print(f"== {name}: {out} exists without meta.json "
                  "(crashed?), skipping", file=sys.stderr)
            continue
        reap(a.parallel)
        print(f"== {name}: start -> {out}", flush=True)
        with open(out_dir / f"{name}.log", "w") as log:
            running[name] = subprocess.Popen(
                [a.python, "-m", "agents.mini_swe_agent.run", a.task_id, out,
                 "--gpu", a.gpu, "--label", a.label,
                 "--max-jobs", str(max_jobs), *passthrough],
                stdout=log, stderr=subprocess.STDOUT)
        time.sleep(a.stagger)
    reap(1)


if __name__ == "__main__":
    main()
