"""Task configuration (benchmark/tasks/<id>/task.toml) and host helpers
shared by the scripts.

Images are per GPU architecture, <PREFIX>/<task_id>:sm<arch> (sm90 on
H100), since the warmed JIT cache and downloaded cubins serve only the
architecture they were built on. A task runs only on its supported_sm:
elsewhere its tests skip themselves, so a patch could not be judged.
"""

import contextlib
import fcntl
import os
import shlex
import subprocess
import time
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

# The project; scripts run from here with python -m.
ROOT      = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmark"
# The docker binary, as mini-swe-agent reads it; needs docker-group membership.
DOCKER    = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")
# Prefix of the names this project creates on the host: task images
# (<PREFIX>/<task_id>:<tag>, tags base and sm<arch>), agent volumes and GPU
# lock files.
PREFIX    = "kernel-task"

# Paths inside the task image and the containers started from it.
REPO_DIR      = "/workspace/flashinfer"   # the FlashInfer checkout (WORKDIR)
JIT_CACHE_DIR = "/root/.cache/flashinfer"
TASK_MOUNT    = "/task"                   # <task>/task, the agent-visible files
BENCH_SCRIPT  = f"{TASK_MOUNT}/bench_task.py"
EVAL_BIN      = "/eval/bin"               # benchmark/evaluation/container
EVAL_TASK     = "/eval/task"              # <task>/eval
EVAL_PATCH    = "/eval/patch.diff"        # the patch being evaluated
EVAL_OUT      = "/out"                    # the result directory on the host


@dataclass
class Task:
    """A task bound to the GPU a script runs it on (see load_task).

    It mixes the task itself (id, dir, config, image_name, base_image,
    visible_tests) with the GPU it runs on (gpu, compute_cap, sm,
    warmed_image), since every script handles one task on one GPU. Split the
    two when something needs a task without a GPU (e.g. a page listing the
    tasks) or one task on several GPUs.
    """
    id: str
    gpu: str          # the GPU's index on this host, as nvidia-smi -i takes
    compute_cap: str  # as nvidia-smi reports it, e.g. "9.0"

    @property
    def dir(self):
        """The task's directory, benchmark/tasks/<task_id>."""
        return BENCHMARK / "tasks" / self.id

    @cached_property
    def config(self):
        """The task's task.toml, read on first use."""
        return tomllib.loads((self.dir / "task.toml").read_text())

    @property
    def sm(self):
        """The SM version as an integer, e.g. 90."""
        return int(self.compute_cap.replace(".", ""))

    @property
    def image_name(self):
        """The name of the task's images, without a tag:
        <PREFIX>/<task_id>."""
        return f"{PREFIX}/{self.id}"

    @property
    def base_image(self):
        """The image with the task's code, before the warm-up."""
        return f"{self.image_name}:base"

    @property
    def warmed_image(self):
        """The image warmed up for this GPU's architecture."""
        return f"{self.image_name}:sm{self.sm}"

    @property
    def visible_tests(self):
        """The visible tests as one shell word list."""
        return shlex.join(self.config["visible_tests"])


def load_task(task_id, gpu):
    """The task on GPU <gpu>; exits on a GPU the task does not support."""
    cc = subprocess.run(["nvidia-smi", "-i", str(gpu),
                         "--query-gpu=compute_cap", "--format=csv,noheader"],
                        capture_output=True, text=True,
                        check=True).stdout.strip()
    task = Task(task_id, str(gpu), cc)
    supported = task.config["supported_sm"]
    if task.sm not in supported:
        raise SystemExit(f"task {task_id} is tested only on SM {supported}; "
                         f"GPU {gpu} is SM{task.sm}")
    return task


def eval_mounts(task, out, patch):
    """Mounts of an evaluation container and the patch argument for
    prepare.sh:

        benchmark/evaluation/container -> EVAL_BIN
        <task>/eval          -> EVAL_TASK
        <task>/task          -> TASK_MOUNT
        <out>                -> EVAL_OUT
        <patch>              -> EVAL_PATCH (unless "none")
    """
    mounts = ["-v", f"{BENCHMARK}/evaluation/container:{EVAL_BIN}:ro",
              "-v", f"{task.dir}/eval:{EVAL_TASK}:ro",
              "-v", f"{task.dir}/task:{TASK_MOUNT}:ro",
              "-v", f"{Path(out).resolve()}:{EVAL_OUT}"]
    if patch == "none":
        return mounts, "none"
    patch_mount = f"{Path(patch).resolve()}:{EVAL_PATCH}:ro"
    return [*mounts, "-v", patch_mount], EVAL_PATCH


def require_profiling_admin_only():
    """Exit unless the host driver restricts GPU performance counters to admins
    (RmProfilingAdminOnly: 1). Only then does leaving out --cap-add SYS_ADMIN
    keep ncu from a timing-only agent; with 0, ncu works in every container.

    How to set:
        echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=1' \\
            | sudo tee /etc/modprobe.d/nvidia-profiling.conf
        sudo update-initramfs -u
        sudo reboot
    """
    value = None
    for line in Path("/proc/driver/nvidia/params").read_text().splitlines():
        if line.startswith("RmProfilingAdminOnly:"):
            value = line.split(":", 1)[1].strip()
    if value != "1":
        raise SystemExit(f"RmProfilingAdminOnly is {value!r}, not 1: "
                         "ncu would work without SYS_ADMIN")


def docker(*args, **kwargs):
    """Run docker; raises on failure unless check=False is given."""
    kwargs.setdefault("check", True)
    return subprocess.run([DOCKER, *map(str, args)], **kwargs)


@contextlib.contextmanager
def gpu_lock(gpu):
    """Hold the host-wide lock of one GPU: agents' tools and timing take it, so
    their GPU work never overlaps. Yields the seconds spent waiting."""
    with open(f"/tmp/{PREFIX}-gpu{gpu}.lock", "w") as f:
        start = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        yield time.time() - start
