"""Where an agent works on a task, whatever the agent.

The agent works in an offline CPU container started from the task's warmed
image: it reads, edits and compiles there, and runs anything that needs the
GPU with the `buildrun` command (bin/buildrun), which builds its tree and hands
the command to the run's dispatcher (dispatcher.py). A Workspace prepares and
cleans up everything around that container:

  - the work directories (repository, JIT cache, scratch): host directories
    filled from the image, mounted by the agent's container and by the GPU
    workers, so the workers see the agent's tree as it is;
  - the dispatcher, with the run's policy and GPU: a core.Gpu of this host,
    or of another host over ssh (core.RemoteHost), which then gets a
    copy of the work directories before each job;
  - what the agent's container needs: its docker run options (docker_args),
    environment (env) and the directories to put first on its PATH (path);
  - <out>/final.patch, the repository's diff when the run ended, which is
    what evaluation scores, and <out>/buildrun_calls.jsonl (usage()).

An agent runner uses it as

    with Workspace(task, gpu, out) as ws:
        start the agent's container from ws.image with ws.docker_args() and
        ws.env, put ws.path first on PATH before every command, prompt the
        agent with buildrun_text(task), run it, then remove the container
"""

import json
import os
import re
import shlex
import subprocess
from importlib import metadata
from pathlib import Path

from benchmark.core import PREFIX, Container, LocalHost
from benchmark.agent_env.dispatcher import (SOCKET_NAME, Dispatcher,
                                            GeneralPolicy)

BIN_DIR = Path(__file__).resolve().parent / "bin"

CALLS_LOG = "buildrun_calls.jsonl"

# Diff of the working tree against commit {base}, untracked files included,
# built in a scratch index so the agent's own git index is left untouched.
# Against the image's commit, not HEAD: the agent may commit its work.
DIFF_CMD = (f"export GIT_INDEX_FILE={Container.TMP}/snapshot.index; "
            "git read-tree {base} && git add -A && "
            "git diff --cached --binary {base}")


def buildrun_text(task):
    """How to run on a GPU, for the agent's prompt."""
    # All of visible_tests, -k selection included: the first file alone may
    # be thousands of tests (93affe19e's ran into the 30-minute command
    # limit) or leave the other visible files out.
    test = shlex.join(task.config.visible_tests)
    bench, shape = Container.BENCH_SCRIPT, task.config.profile.shape
    task_mount, scratch = Container.TASK_MOUNT, Container.SCRATCH
    tmp = Container.TMP
    return f"""
## Running on a GPU

Your shell has no GPU. You can read, edit and compile code here; to run
anything on a GPU (tests, benchmarks, profilers, your own scripts), prefix
the command with `buildrun`:

    buildrun pytest {test} -x
    buildrun python {bench}           # median GPU time per shape
    buildrun python {bench} --check   # also check that the results are correct
    buildrun 'python {bench} | tail'  # quote a pipeline
    buildrun ncu -k regex:KERNEL --launch-count 1 python {bench} \\
        --shape {shape}

`buildrun` first builds your current tree, then runs the command on a GPU in
the same directories (the repository, {task_mount} and {scratch}) and prints
its output. pytest, ncu and nsys work only through `buildrun`. Put the files
you create for these runs, such as your own scripts or shapes, under
{scratch}.

Outside the repository and {scratch}, the filesystem is read-only (installed
packages included), except {tmp}, which is for your shell's temporary files:
GPU runs do not see it. Only your changes to the repository are evaluated.
"""


def git_commit(directory):
    """The commit of the git repository whose top directory is <directory>,
    marked dirty when it has uncommitted changes; None if <directory> is not
    the top of a repository (e.g. a copy installed with pip, which may sit
    inside an unrelated one)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(directory), *args],
                              capture_output=True, text=True).stdout.strip()
    if git("rev-parse", "--show-toplevel") != str(Path(directory).resolve()):
        return None
    dirty = "-dirty" if git("status", "--porcelain") else ""
    commit = git("rev-parse", "--verify", "--quiet", "HEAD") or "no-commit"
    return commit + dirty


def code_version():
    """The installed version of this project, plus its git commit when it
    runs from a clone of its repository."""
    package = Path(__file__).resolve().parents[1]
    dists = metadata.packages_distributions().get(package.name, [])
    version = metadata.version(dists[0]) if dists else "unknown"
    commit = git_commit(package.parent)
    return f"{version}+{commit}" if commit else version


class Workspace:
    """One run's work directories and dispatcher (see the module doc)."""

    def __init__(self, task, gpu, out, *, policy=None, bins=(),
                 keep_work=False):
        """gpu: the core.Gpu that runs the GPU work, here or on another host
          (core.RemoteHost); the agent's container runs here either way.
        policy: the dispatcher's Policy (default: any command).
        bins: host directories of extra commands, put first on the agent's
          PATH, before buildrun and the placeholders.
        keep_work: keep the work directories (<out>/work) after the run."""
        task.check_gpu(gpu)
        self.task, self.gpu, self.out = task, gpu, Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.local = LocalHost()  # runs the agent's container
        self.policy = policy or GeneralPolicy()
        self.root = self.out / "work"
        self.keep_work = keep_work
        self.image = task.warmed_image(gpu)
        # Names the run's containers: unique per run on this host.
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", self.out.name)
        self.name = f"{PREFIX}-{slug}-{os.getpid()}"
        # Mounted by the agent's container and the GPU workers alike:
        # container path -> (host path, read-only). The writable ones are
        # the work directories.
        self.mounts = {
            Container.REPO_DIR: (self.root / "ws", False),
            Container.JIT_CACHE_DIR: (self.root / "cache", False),
            Container.SCRATCH: (self.root / "scratch", False),
            Container.TASK_MOUNT: (task.visible_dir, True)}
        # The agent's container has no GPU to detect the target from. Given
        # the compute capability without a suffix (e.g. 9.0), FlashInfer adds
        # the suffix (a, f or none) as it does for a detected GPU, so these
        # builds match the image's warmed JIT cache. MAX_JOBS: the compile
        # jobs the task's build can keep busy (task.toml).
        self.build_env = {"FLASHINFER_CUDA_ARCH_LIST": gpu.compute_cap,
                          "FLASHINFER_JIT_DEBUG": "0",
                          "MAX_JOBS": str(task.config.max_jobs)}
        # Commands for the agent's PATH, in order: extra ones first.
        self.bins = {f"{Container.EXTRA_BIN}{i}": Path(b).resolve()
                     for i, b in enumerate(bins)}
        self.bins[Container.AGENT_BIN] = BIN_DIR
        self.dispatcher = None
        self.base = None  # the image's commit of the repository (_fill)

    @property
    def path(self):
        """The directories to put first on the agent's PATH."""
        return ":".join(self.bins)

    @property
    def env(self):
        """Environment variables for the agent's container."""
        return {**self.build_env,
                "BUILDRUN_BUILD_CMD": self.task.config.build_cmd,
                "BUILDRUN_BUILD_DIR": Container.REPO_DIR,
                "BUILDRUN_BUILD_TIMEOUT": str(Dispatcher.BUILD_TIMEOUT),
                "DISPATCHER_SOCKET":
                    f"{Container.DISPATCHER_DIR}/{SOCKET_NAME}"}

    def docker_args(self):
        """docker run options for the agent's container: no network, the
        work directories, /task, the dispatcher's socket and the commands.
        The rest is read-only but a tmpfs at Container.TMP, so the agent
        cannot change what the GPU workers and evaluation would not see."""
        args = ["--network", "none", "--read-only", "--tmpfs", Container.TMP,
                "-v", f"{self.dispatcher.dir}:{Container.DISPATCHER_DIR}"]
        for path, (host, readonly) in self.mounts.items():
            args += ["-v", f"{host}:{path}" + (":ro" if readonly else "")]
        for path, host in self.bins.items():
            args += ["-v", f"{host}:{path}:ro"]
        return args

    def __enter__(self):
        try:
            # The workers' host needs the image too.
            found = self.gpu.host.docker("image", "inspect", self.image,
                                         capture_output=True, text=True,
                                         check=False)
            if found.returncode:
                raise RuntimeError(f"image {self.image} not found on "
                                   f"{self.gpu.host}: {found.stderr}")
            self._fill()
            self.dispatcher = Dispatcher(
                self.policy, self.gpu, self.image, self.mounts,
                self.build_env, self.out / CALLS_LOG, self.name).start()
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *exc):
        """Write final.patch, then stop the dispatcher and remove the work
        directories. The agent's container should be gone by now."""
        try:
            (self.out / "final.patch").write_text(self.diff() or "")
        finally:
            self._close()

    def diff(self, container_id=None):
        """The repository's diff against the image, or None on failure: in
        the agent's running container <container_id>, else in a fresh one
        on the work directories."""
        if container_id:
            args = ["exec", "-w", Container.REPO_DIR, container_id, "bash"]
        else:
            repo = self.mounts[Container.REPO_DIR][0]
            args = ["run", "--rm", "--network", "none",
                    "--entrypoint", "bash",  # the image's prints a banner
                    "-v", f"{repo}:{Container.REPO_DIR}",
                    "-w", Container.REPO_DIR, self.image]
        out = self.local.docker(*args, "-c", DIFF_CMD.format(base=self.base),
                                capture_output=True, text=True, check=False)
        return out.stdout if out.returncode == 0 else None

    def usage(self):
        """Totals over the run's buildrun commands so far."""
        log = self.out / CALLS_LOG
        calls = ([json.loads(line) for line in log.read_text().splitlines()]
                 if log.exists() else [])
        return {
            "buildrun_calls": len(calls),
            "build_seconds": round(sum(c.get("build_s") or 0 for c in calls)),
            "sync_seconds": round(sum(c.get("sync_s", 0) for c in calls)),
            "gpu_queue_seconds": round(sum(c.get("wait_s", 0)
                                           for c in calls)),
            "gpu_seconds": round(sum(c.get("gpu_s", 0) for c in calls)),
        }

    def _fill(self):
        """Copy the image's repository and JIT cache into the work
        directories, as root inside a container, so ownership and modes match
        the image, and note the repository's commit (self.base)."""
        args, copies = [], []
        work = [(path, host) for path, (host, readonly)
                in self.mounts.items() if not readonly]
        for i, (path, host) in enumerate(work):
            host.mkdir(parents=True, exist_ok=True)
            args += ["-v", f"{host}:/fill/{i}"]
            if path != Container.SCRATCH:
                copies.append(f"cp -a {path}/. /fill/{i}/")
        copies.append(f"git -C {Container.REPO_DIR} rev-parse HEAD")
        filled = self.local.docker(
            "run", "--rm", "--network", "none",
            "--entrypoint", "bash",  # the image's prints a banner
            *args, self.image, "-c", " && ".join(copies),
            capture_output=True, text=True)
        self.base = filled.stdout.strip()

    def _close(self):
        """Stop the dispatcher, then remove the work directories (unless
        keep_work); their files belong to root."""
        try:
            if self.dispatcher:
                self.dispatcher.stop()
                self.dispatcher = None
        finally:
            if not self.keep_work:
                removed = self.local.run(
                    [*self.local.SUDO, "rm", "-rf", self.root],
                    capture_output=True, text=True)
                if removed.returncode:
                    print(f"could not remove {self.root}: {removed.stderr}")
