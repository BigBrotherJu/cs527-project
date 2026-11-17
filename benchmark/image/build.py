"""Build <repo>:base (docker build, no GPU), then warm it up on a GPU and
commit the result as <repo>:sm<arch>, where <repo> is the task's image
repository (Task.image_repo). Run it on a host with a GPU of each
architecture you need.

    python3 -m benchmark.image.build <task_id> [gpu_index]

The warm-up runs the visible tests and bench_task.py once, so the JIT modules
and downloaded cubins they need are in the image (agents and evaluation run
offline).
"""

import argparse
import os
import re
from pathlib import Path

from benchmark.task import (BENCH_SCRIPT, REPO_DIR, TASK_MOUNT, docker,
                            load_task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("gpu", nargs="?", default="0")
    a = ap.parse_args()
    task = load_task(a.task_id, a.gpu)
    ref_commit = task.config["ref_commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", ref_commit):
        raise SystemExit("ref_commit must be a full 40-char hash "
                         f"(GitHub refuses short ones), got: {ref_commit}")

    base = f"{task.image_repo}:base"
    print(f"== build {base}", flush=True)
    docker("build",
           "--build-arg", f"BASE_IMAGE={task.config['base_image']}",
           "--build-arg", f"REF_COMMIT={ref_commit}",
           "--build-arg", f"REPO_DIR={REPO_DIR}",
           "--build-arg", f"TASK_MOUNT={TASK_MOUNT}",
           "--build-context", f"task={task.dir}/task",
           "-t", base, Path(__file__).parent)  # the Dockerfile's directory

    # The JIT cache lands in JIT_CACHE_DIR, under root's home, so agent and
    # evaluation containers must run as root with HOME=/root. The amend folds
    # anything the warm-up left in the tree into the initial commit, out of
    # the agent's diff.
    # FLASHINFER_JIT_VERBOSE is exported inside bash: a -e variable would be
    # baked into the committed image. FLASHINFER_JIT_DEBUG=0 is required with
    # it: unset, the JIT treats VERBOSE=1 as a debug build (-O0, ~100x slower),
    # whose cache entries a normal run would not reuse.
    print(f"== warm up on GPU {task.gpu} -> {task.image}", flush=True)
    warmup = ("set -e; "
              "export FLASHINFER_JIT_VERBOSE=1 FLASHINFER_JIT_DEBUG=0; "
              f"pytest -q {task.visible_tests}; python {BENCH_SCRIPT}; "
              "git add -A; git commit -q --amend --no-edit; "
              "git status --short")
    warm = f"warm-{task.id}-{os.getpid()}"
    try:
        docker("run", "--name", warm, "--gpus", f'"device={task.gpu}"',
               "--ipc=host", "-w", REPO_DIR, base,
               "bash", "-c", warmup)
        docker("commit", "--change", 'CMD ["sleep", "infinity"]',
               warm, task.image, capture_output=True)
    finally:
        docker("rm", "-f", warm, capture_output=True, check=False)
    docker("images", task.image_repo)


if __name__ == "__main__":
    main()
