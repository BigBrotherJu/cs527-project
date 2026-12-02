"""The benchmark's core objects, used by every script:

  Container  paths inside the task image and the containers started from it
  Host       a machine that runs docker: LocalHost here, RemoteHost over
             ssh
  Gpu        one GPU of a host: its compute capability and its lock
  Task       a task (benchmark/tasks/<id>/task.toml), apart from any GPU

Images are per GPU architecture, <PREFIX>/<task_id>:sm<arch> (sm90 on
H100), since the warmed JIT cache and downloaded cubins serve only the
architecture they were built on. A task runs only on its supported_sm:
elsewhere its tests skip themselves, so a patch could not be judged.
"""

import contextlib
import fcntl
import hashlib
import os
import re
import shlex
import socket
import subprocess
import time
import tomllib
from dataclasses import dataclass, fields
from datetime import datetime
from functools import cached_property
from pathlib import Path

# Prefix of the names this project creates on a host: task images
# (<PREFIX>/<task_id>:<tag>, tags base and sm<arch>), containers, GPU lock
# files and work directories. The one module-level constant: it belongs to
# no single class.
PREFIX = "kernel-task"


class Container:
    """Paths inside the task image and the containers started from it.
    Used as Container.NAME, they read apart from paths on the host."""

    # The task image.
    REPO_DIR      = "/workspace/flashinfer"  # the FlashInfer repo (WORKDIR)
    JIT_CACHE_DIR = "/root/.cache/flashinfer"
    TASK_MOUNT    = "/task"                  # <task>/task, the agent's files
    BENCH_SCRIPT  = f"{TASK_MOUNT}/bench_task.py"

    # Evaluation containers.
    EVAL_BIN      = "/eval/bin"              # benchmark/evaluation/container
    EVAL_TASK     = "/eval/task"             # <task>/eval
    EVAL_PATCH    = "/eval/patch.diff"       # the patch being evaluated
    EVAL_OUT      = "/out"                   # the evaluation's results

    # The agent's container (benchmark/agent_env).
    AGENT_BIN      = "/agent/bin"       # agent_env/bin: buildrun, placeholders
    EXTRA_BIN      = "/agent/extra"     # + index: a run's extra commands
    SCRATCH        = "/scratch"         # the agent's own files, not the repo
    TMP            = "/tmp"             # tmpfs: writable, the GPU sees none
    DISPATCHER_DIR = "/run/dispatcher"  # the dispatcher's socket directory


class Host:
    """A machine that runs docker. Subclasses say how commands reach it
    (cmd, docker_cmd, lock) and how a run's directories get there (place,
    push, pull, clean); run, docker and read work through them."""

    # For the files that containers write, which belong to root: every host
    # needs passwordless sudo.
    SUDO = ["sudo", "-n"]

    def cmd(self, argv):
        """The local command line that runs <argv> on this host."""
        raise NotImplementedError

    def docker_cmd(self, argv):
        """The local command line of docker <argv> on this host."""
        raise NotImplementedError

    def lock(self, path):
        """Context manager holding an exclusive lock on file <path> of this
        host; yields the seconds spent waiting."""
        raise NotImplementedError

    def place(self, run, mounts):
        """Make room on this host for <mounts> (container path -> (path
        here, read-only)) of run <run>; returns them with this host's
        paths. Once per run, before push."""
        raise NotImplementedError

    def push(self, run, mounts):
        """Bring this host's copy of <mounts> of run <run> up to date."""
        raise NotImplementedError

    def pull(self, run, mounts):
        """Copy the writable <mounts> of run <run> back from this host."""
        raise NotImplementedError

    def clean(self, run):
        """Remove what place and push left on this host for run <run>."""
        raise NotImplementedError

    def run(self, argv, **kwargs):
        """Run <argv> on this host to completion (subprocess.run)."""
        return subprocess.run(self.cmd(argv), **kwargs)

    def popen(self, argv, **kwargs):
        """Start <argv> on this host (subprocess.Popen)."""
        return subprocess.Popen(self.cmd(argv), **kwargs)

    def docker(self, *args, **kwargs):
        """Run docker <args>; raises on failure unless check=False."""
        kwargs.setdefault("check", True)
        return subprocess.run(self.docker_cmd([*map(str, args)]), **kwargs)

    def docker_popen(self, *args, **kwargs):
        """Start docker <args> (subprocess.Popen)."""
        return subprocess.Popen(self.docker_cmd([*map(str, args)]),
                                **kwargs)

    def read(self, path):
        """The text of file <path> on this host."""
        return self.run(["cat", path], capture_output=True, text=True,
                        check=True).stdout


class LocalHost(Host):
    """This machine. Containers here mount its directories directly."""

    # The docker binary, as mini-swe-agent reads it; needs docker-group
    # membership.
    DOCKER = os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker")

    def cmd(self, argv):
        return list(argv)

    def docker_cmd(self, argv):
        return [self.DOCKER, *argv]

    @contextlib.contextmanager
    def lock(self, path):
        with open(path, "w") as f:
            start = time.time()
            fcntl.flock(f, fcntl.LOCK_EX)
            yield time.time() - start

    def place(self, run, mounts):
        return mounts

    def push(self, run, mounts):
        pass

    def pull(self, run, mounts):
        pass

    def clean(self, run):
        pass

    def __str__(self):
        return "localhost"


class RemoteHost(Host):
    """The machine <destination> (user@host), reached over ssh with private
    key <key>: a GPU host, while the agents compile on this machine (the CPU
    host). Every ssh gets the key explicitly: rsync runs under sudo, as root,
    whose ssh would not find a key in your home directory.

    The two need no shared filesystem: place makes a directory here for
    each of the run's mounts, once; before each job, push copies the mounts
    there with rsync (only what changed, keeping modification times, so
    ninja here finds the JIT modules up to date), the worker runs here with
    docker, and pull copies the writable mounts back, keeping the files
    changed on the CPU host since the push (see pull).

    A GPU's lock lives here, where evaluation takes it too: an ssh session
    holds it with flock for each job, so agents on any number of CPU hosts
    and evaluation here all queue on the same lock.

    Requirements: ssh from the CPU host without a password (a key); rsync
    and passwordless sudo on both hosts (the work directories belong to
    root, as the containers that write them run as root, so rsync, mkdir and
    rm run under sudo at both ends); the task's warmed image on both hosts
    (the CPU host for the agent's container, this one for the workers)."""

    # Where runs keep their copies of the mounts on the GPU host.
    WORK = f"/var/tmp/{PREFIX}-work"
    LOCKED = "locked"  # printed by the lock holder once it has the lock
    # ssh connections share one TCP connection per local user and target
    # (rsync's ssh runs as root, so %u keeps root's apart), kept for a while
    # after the last use: a buildrun makes about ten.
    CONTROL_PATH = f"/tmp/{PREFIX}-ssh-%u-%C"

    def __init__(self, destination, key):
        self.destination = destination
        self.options = [
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={Path.home() / '.ssh/known_hosts'}",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={self.CONTROL_PATH}",
            "-o", "ControlPersist=10m",
            "-i", str(Path(key).expanduser().resolve())]

    def __str__(self):
        return self.destination

    def cmd(self, argv):
        return ["ssh", *self.options, self.destination, shlex.join(argv)]

    def docker_cmd(self, argv):
        return self.cmd(["docker", *argv])

    @contextlib.contextmanager
    def lock(self, path):
        """The lock is released when the ssh session ends, also if this
        process dies."""
        holder = self.popen(
            ["flock", path, "sh", "-c",
             f"echo {self.LOCKED}; exec cat >/dev/null"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        start = time.time()
        try:
            if holder.stdout.readline().strip() != self.LOCKED:
                raise RuntimeError(f"could not lock {path} on {self}")
            yield time.time() - start
        finally:
            holder.stdin.close()  # cat exits, flock releases the lock
            try:
                holder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                holder.kill()

    def place(self, run, mounts):
        """Raises RuntimeError if the directories cannot be made."""
        there = {path: (self._path(run, here), readonly)
                 for path, (here, readonly) in mounts.items()}
        made = self.run([*self.SUDO, "mkdir", "-p",
                         *(remote for remote, _ in there.values())],
                        capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(f"could not make the run's directories on "
                               f"{self}: {made.stderr}")
        return there

    def push(self, run, mounts):
        """Raises CalledProcessError, with rsync's message as stderr. The
        copy on this host becomes exactly the CPU host's (--delete)."""
        for here, _ in mounts.values():
            remote = self._path(run, here)
            self._rsync(f"{here}/", f"{self.destination}:{remote}/",
                        "--delete")

    def pull(self, run, mounts):
        """Raises CalledProcessError, with rsync's message as stderr.

        Normally the agent waits for its buildrun command, so its tree does
        not change during the job. It can, though: after mini's command
        timeout the job may still run, and an agent may run buildrun in the
        background. So a file changed on the CPU host since the push is kept
        (--update: the newer file wins) rather than overwritten with the
        job's copy. The price: no --delete, so a file the job deleted stays
        on the CPU host, and one the agent deleted meanwhile comes back."""
        for here, readonly in mounts.values():
            if not readonly:
                remote = self._path(run, here)
                self._rsync(f"{self.destination}:{remote}/", f"{here}/",
                            "--update")

    def clean(self, run):
        self.run([*self.SUDO, "rm", "-rf", self._dir(run)],
                 capture_output=True)

    def _dir(self, run):
        """Run <run>'s directory on this host, unique together with the
        name of the machine the run is on."""
        return f"{self.WORK}/{socket.gethostname()}-{run}"

    def _path(self, run, here):
        """Where directory <here> of run <run> is copied on this host."""
        digest = hashlib.sha1(str(here).encode()).hexdigest()[:12]
        return f"{self._dir(run)}/{digest}"

    def _rsync(self, source, target, *options):
        local_sudo = ([] if os.geteuid() == 0
                      else [*self.SUDO, "--preserve-env=SSH_AUTH_SOCK"])
        subprocess.run(
            [*local_sudo, "rsync", "-a", "--numeric-ids", *options,
             "-e", shlex.join(["ssh", *self.options]),
             "--rsync-path", shlex.join([*self.SUDO, "rsync"]),
             source, target],
            check=True, capture_output=True, text=True)


class Gpu:
    """GPU <index> of <host>, as nvidia-smi -i takes it."""

    # Its lock file on the host: agents' GPU commands and evaluation take
    # it, so their GPU work never overlaps.
    LOCK = "/tmp/{prefix}-gpu{index}.lock"

    def __init__(self, host, index):
        self.host, self.index = host, str(index)

    @cached_property
    def compute_cap(self):
        """As nvidia-smi reports it, e.g. "9.0"; read on first use."""
        return self.query("compute_cap")

    @property
    def sm(self):
        """The SM version as an integer, e.g. 90."""
        return int(self.compute_cap.replace(".", ""))

    def smi(self, *args, smi=("nvidia-smi",)):
        """The command <smi> -i <index> <args>, to run on the host; smi is
        e.g. ("sudo", "nvidia-smi") for commands that change the GPU."""
        return [*smi, "-i", self.index, *args]

    def query(self, field):
        """nvidia-smi's value of <field>, e.g. "clocks.sm"; raises
        CalledProcessError if nvidia-smi does not know it."""
        return self.host.run(
            self.smi(f"--query-gpu={field}", "--format=csv,noheader,nounits"),
            capture_output=True, text=True, check=True).stdout.strip()

    def lock_clocks(self, mhz, smi):
        """Lock the SM clock at <mhz>; raises on failure."""
        self.host.run(self.smi("-lgc", f"{mhz},{mhz}", smi=smi),
                      stdout=subprocess.DEVNULL, check=True)

    def reset_clocks(self, smi):
        """Undo lock_clocks; returns whether it worked."""
        return self.host.run(self.smi("-rgc", smi=smi),
                             stdout=subprocess.DEVNULL).returncode == 0

    def lock(self):
        """Hold this GPU's lock; yields the seconds spent waiting."""
        return self.host.lock(
            self.LOCK.format(prefix=PREFIX, index=self.index))

    def docker_args(self):
        """docker run options that give a container this GPU (and the
        host's IPC namespace, for CUDA's shared memory)."""
        return ["--gpus", f"device={self.index}", "--ipc=host"]

    def __str__(self):
        return f"GPU {self.index} on {self.host}"

    @staticmethod
    def add_args(ap):
        """--gpu and --gpu-host, for a runner's argparse parser."""
        ap.add_argument("--gpu", default="0",
                        help="the GPU's index on its host (default: 0)")
        ap.add_argument("--gpu-host", nargs=2,
                        metavar=("USER@HOST", "SSH_KEY"),
                        help="run the GPU work on this machine over ssh, "
                             "logging in with this private key, instead "
                             "of here")

    @classmethod
    def from_args(cls, args):
        """The Gpu that add_args' options name."""
        host = RemoteHost(*args.gpu_host) if args.gpu_host else LocalHost()
        return cls(host, args.gpu)


@dataclass(frozen=True)
class TaskConfig:
    """task.toml, the one schema of its fields; README.md (Task format) says
    what each means."""

    @dataclass(frozen=True)
    class Profile:
        """task.toml's [profile], for profiling tools."""
        kernel: str  # ncu -k regex: the kernels the task is about
        shape: str   # shape in task/shapes.json to profile when none is named

    title: str
    upstream_pr: str
    pr_created_at: datetime
    pr_merged_at: datetime
    ref_commit: str          # the upstream commit; the image holds its parent
    ci_image: str            # the image the task image is built on
    supported_sm: list[int]  # the architectures the task's tests cover
    visible_tests: list[str]  # pytest arguments
    hidden_test_dir: str     # where evaluation copies the hidden tests
    build_cmd: str           # compiles the task's JIT module
    max_jobs: int            # compile jobs that keep build_cmd busy
    profile: Profile

    @classmethod
    def parse(cls, raw):
        """The TaskConfig of parsed task.toml <raw>; raises ValueError on
        missing or unknown fields, or a malformed value."""
        problems = (cls._field_problems(cls, raw)
                    + cls._field_problems(cls.Profile,
                                          raw.get("profile", {}), "profile."))
        if problems:
            raise ValueError("task.toml: " + "; ".join(problems))
        return cls(**{**raw, "profile": cls.Profile(**raw["profile"])})

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{40}", self.ref_commit):
            raise ValueError("task.toml: ref_commit must be a full 40-char "
                             "hash (GitHub refuses short ones), got: "
                             f"{self.ref_commit}")

    @staticmethod
    def _field_problems(schema, raw, prefix=""):
        """What keeps dict <raw> from being dataclass <schema>: missing and
        unknown fields, named with <prefix>."""
        names = [f.name for f in fields(schema)]
        problems = []
        if missing := [prefix + n for n in names if n not in raw]:
            problems.append("missing " + ", ".join(missing))
        if unknown := [prefix + k for k in raw if k not in names]:
            problems.append("unknown " + ", ".join(unknown))
        return problems


class Task:
    """Task <id>, whose files are in Task.DIR/<id>."""

    # The tasks, package data of this package.
    DIR = Path(__file__).resolve().parent / "tasks"

    def __init__(self, task_id):
        """Task <task_id>; raises ValueError on a malformed task.toml."""
        self.id = task_id
        raw = tomllib.loads((self.dir / "task.toml").read_text())
        try:
            self.config = TaskConfig.parse(raw)
        except ValueError as e:
            raise ValueError(f"task {task_id}: {e}") from None

    def check_gpu(self, gpu):
        """Raise ValueError unless the task supports <gpu>'s architecture:
        elsewhere its tests skip themselves, so a patch could not be
        judged."""
        supported = self.config.supported_sm
        if gpu.sm not in supported:
            raise ValueError(f"task {self.id} is tested only on SM "
                             f"{supported}; {gpu} is SM{gpu.sm}")

    # The task's directories and files.

    @property
    def dir(self):
        return self.DIR / self.id

    @property
    def visible_dir(self):
        """The files the agent sees, at Container.TASK_MOUNT in containers:
        TASK.md, bench_task.py, shapes.json."""
        return self.dir / "task"

    @property
    def eval_dir(self):
        """Evaluation only, at Container.EVAL_TASK in its containers:
        ref.patch, the hidden tests and shapes."""
        return self.dir / "eval"

    @property
    def prompt(self):
        """The task's prompt (TASK.md)."""
        return (self.visible_dir / "TASK.md").read_text()

    @property
    def ref_patch(self):
        """The upstream diff, the reference solution."""
        return self.eval_dir / "ref.patch"

    # Images.

    @property
    def image_name(self):
        """The name of the task's images, without a tag:
        <PREFIX>/<task_id>."""
        return f"{PREFIX}/{self.id}"

    @property
    def base_image(self):
        """The image with the task's code, before the warm-up."""
        return f"{self.image_name}:base"

    def warmed_image(self, gpu):
        """The image warmed up for <gpu>'s architecture."""
        return f"{self.image_name}:sm{gpu.sm}"
