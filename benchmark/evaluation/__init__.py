"""Evaluating patches: correctness, timing, and agent runs."""

import json
from pathlib import Path

from benchmark.core import Container, LocalHost


# Seconds an evaluation step may take (a build, a test suite, a check): a
# hung kernel must not hold the GPU.
STEP_TIMEOUT = 1800

# Files of a correctness.py result directory.
STATUS = "status.txt"         # "<step> <exit code>" per step, written last
COUNTS = "test_counts.json"   # per-test outcomes (test_counts.py)


def verdict(result):
    """The verdict on a correctness.py result directory: "correct", "not
    evaluated", or "incorrect: <reasons>". A patch is correct when every
    step passed and every test has the same outcome as in the baseline."""
    status = Path(result) / STATUS
    if not status.exists():
        return "not evaluated"
    steps = dict(line.split() for line in status.read_text().splitlines()
                 if line.strip())
    failed = [step for step, code in steps.items() if code != "0"]
    counts_file = Path(result) / COUNTS
    counts = (json.loads(counts_file.read_text())
              if counts_file.exists() else {})
    if "differs_from_base" not in counts:
        # test_counts.py refused the comparison (e.g. another device) or
        # did not run: the test outcomes were never checked.
        return "incorrect: " + ", ".join(failed + ["not compared with base"])
    differs = sum(len(tests) for tests in counts["differs_from_base"].values())
    if failed or differs:
        reasons = failed + ([f"{differs} tests differ from base"]
                            if differs else [])
        return "incorrect: " + ", ".join(reasons)
    return "correct"


def require_local(gpu):
    """Evaluation runs on the GPU's own host: it mounts local paths and
    locks the GPU's clocks there."""
    if not isinstance(gpu.host, LocalHost):
        raise ValueError(f"evaluation must run on the host of {gpu}")


# Mounted into evaluation containers at Container.EVAL_BIN.
EVAL_HELPERS = Path(__file__).resolve().parent / "container"


def eval_mounts(task, out, patch):
    """Mounts of an evaluation container and the patch argument for
    prepare.sh:

        evaluation/container -> Container.EVAL_BIN
        <task>/eval          -> Container.EVAL_TASK
        <task>/task          -> Container.TASK_MOUNT
        <out>                -> Container.EVAL_OUT
        <patch>              -> Container.EVAL_PATCH (unless "none")
    """
    mounts = ["-v", f"{EVAL_HELPERS}:{Container.EVAL_BIN}:ro",
              "-v", f"{task.eval_dir}:{Container.EVAL_TASK}:ro",
              "-v", f"{task.visible_dir}:{Container.TASK_MOUNT}:ro",
              "-v", f"{Path(out).resolve()}:{Container.EVAL_OUT}"]
    if patch == "none":
        return mounts, "none"
    patch_mount = f"{Path(patch).resolve()}:{Container.EVAL_PATCH}:ro"
    return [*mounts, "-v", patch_mount], Container.EVAL_PATCH
