"""Nsight Compute report of one launch of the task's kernel on one shape.

Runs in the GPU worker for an agent's `profile` command:

    python profile_task.py <select|full> <kernel_regex>
        [--shape NAME | --shapes FILE]
        [--section S ...] [--metrics LIST] [--set SET] [--save]

`select` passes the agent's --section/--metrics/--set to ncu (default: ncu's
basic set); `full` ignores them and collects `--set full`. The shape is one
entry of the task's shapes file by name (gpu_tools.py passes the task's
profile shape when the agent names none) or the first entry of the agent's
own shapes file. With --save the report is also written to
<save dir>/profile-<n>.txt, where the agent can page through it.

gpu_tools.py sets the paths in the worker's environment: PROFILE_BENCH (the
task's bench_task.py), PROFILE_SHAPES (its shapes file) and PROFILE_SAVE_DIR.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    # No abbreviations: gpu_tools.py checks the agent's options by full name.
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=["select", "full"])
    ap.add_argument("kernel")
    ap.add_argument("--shape")
    ap.add_argument("--shapes", default=os.environ["PROFILE_SHAPES"])
    ap.add_argument("--section", action="append", default=[])
    ap.add_argument("--metrics")
    ap.add_argument("--set", dest="metric_set")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    # bench_task.py runs every shape in its file, so give it a file of one.
    spec = json.loads(Path(a.shapes).read_text())
    shapes = [s for s in spec["shapes"] if a.shape in (None, s["name"])]
    if not shapes:
        names = [s["name"] for s in spec["shapes"]]
        sys.exit(f"no shape named {a.shape!r} in {a.shapes}; names: {names}")
    one = Path("/tmp/profile_shape.json")
    one.write_text(json.dumps({"defaults": spec.get("defaults", {}),
                               "shapes": shapes[:1]}))

    what = ["--set", "full"]
    if a.mode == "select":
        what = ([f"--section={s}" for s in a.section]
                + (["--metrics", a.metrics] if a.metrics else [])
                + (["--set", a.metric_set] if a.metric_set else []))
    # The first matching launch; ncu flushes caches before it by default, like
    # the benchmark's cold-L2 timing.
    cmd = ["ncu", "-k", f"regex:{a.kernel}", "--launch-count", "1", *what,
           "python", os.environ["PROFILE_BENCH"], "--shapes", str(one),
           "--repeat-ms", "1"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    report = (f"shape: {shapes[0]['name']}\n$ {' '.join(cmd)}\n\n"
              f"{out.stdout}{out.stderr}")
    if a.save:
        save_dir = Path(os.environ["PROFILE_SAVE_DIR"])
        n = len(list(save_dir.glob("profile-*.txt"))) + 1
        path = save_dir / f"profile-{n}.txt"
        path.write_text(report)
        report = f"(full report saved to {path})\n{report}"
    print(report)
    sys.exit(out.returncode)


if __name__ == "__main__":
    main()
