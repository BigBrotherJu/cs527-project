"""Build the task's base image (Task.base_image; docker build, no GPU), then
warm it up on a GPU and commit the result as its warmed image
(Task.warmed_image, one per GPU architecture). Run it on a host with a GPU of
each architecture you need.

    python3 -m benchmark.image.build <task_id> [gpu_index]

The warm-up runs the visible tests and bench_task.py once, so the JIT modules
and downloaded cubins they need are in the image (agents and evaluation run
offline).
"""

import argparse
import os
import shlex
from pathlib import Path

from benchmark.core import Container, Gpu, LocalHost, Task

# FlashInfer's AOT module directory, relative to Container.REPO_DIR (see
# main).
AOT_DIR = "flashinfer/data/aot"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("gpu", nargs="?", default="0")
    a = ap.parse_args()
    gpu = Gpu(LocalHost(), a.gpu)
    task = Task(a.task_id)
    task.check_gpu(gpu)
    docker = gpu.host.docker
    ref_commit = task.config.ref_commit

    image_name = task.image_name
    base_image = task.base_image
    warmed_image = task.warmed_image(gpu)

    print(f"== build {base_image}", flush=True)
    docker("build",
           "--build-arg", f"CI_IMAGE={task.config.ci_image}",
           "--build-arg", f"REF_COMMIT={ref_commit}",
           "--build-arg", f"REPO_DIR={Container.REPO_DIR}",
           "--build-arg", f"TASK_MOUNT={Container.TASK_MOUNT}",
           "--build-context", f"task={task.visible_dir}",
           "-t", base_image, Path(__file__).parent)  # Dockerfile's directory

    # The JIT cache lands in Container.JIT_CACHE_DIR, under root's home, so
    # agent and evaluation containers must run as root with HOME=/root. The
    # amend folds anything the warm-up left in the tree into the initial
    # commit, out of the agent's diff.
    # FLASHINFER_JIT_VERBOSE is exported inside bash: a -e variable would be
    # baked into the committed image. FLASHINFER_JIT_DEBUG=0 is required with
    # it: unset, the JIT treats VERBOSE=1 as a debug build (-O0, ~100x slower),
    # whose cache entries a normal run would not reuse.
    # Before the warm-up, the AOT directory is replaced by an empty file.
    # Newer upstream tests/attention/conftest.py prebuilds the modules of some
    # test files and links their .so into it, and a module found there is
    # loaded as is, never rebuilt: kernel edits (an agent's, or a patch under
    # evaluation) would be silently ignored. Under a file nothing can be
    # created, so that staging fails (the conftest catches it and falls back
    # to the ordinary JIT, which tracks header dependencies) and the modules
    # stay in the JIT cache only. FLASHINFER_AOT_DIR is flashinfer/data/aot
    # unless flashinfer-jit-cache is installed, which no CI image has.
    print(f"== warm up on {gpu} -> {warmed_image}", flush=True)
    warm_cmd = ("set -e; "
                "export FLASHINFER_JIT_VERBOSE=1 FLASHINFER_JIT_DEBUG=0; "
                f"rm -rf {AOT_DIR}; touch {AOT_DIR}; "
                f"pytest -q {shlex.join(task.config.visible_tests)}; "
                f"python {Container.BENCH_SCRIPT}; "
                "git add -A; git commit -q --amend --no-edit; "
                "git status --short")
    tmp_container = f"warm-{task.id}-{os.getpid()}"
    try:
        docker("run", "--name", tmp_container, *gpu.docker_args(),
               "-w", Container.REPO_DIR, base_image,
               "bash", "-c", warm_cmd)
        # Keep the base image's CMD: commit would take the warm-up's.
        cmd = docker("image", "inspect", "--format", "{{json .Config.Cmd}}",
                     base_image, capture_output=True, text=True).stdout
        docker("commit", "--change", f"CMD {cmd.strip()}",
               tmp_container, warmed_image, capture_output=True)
    finally:
        docker("rm", "-f", tmp_container, capture_output=True, check=False)
    docker("images", image_name)


if __name__ == "__main__":
    main()
