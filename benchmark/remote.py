"""A GPU host reached over ssh: compile on this machine, run on that one.

The agents run on this machine (the CPU host), where they edit and compile;
only the GPU work goes to the GPU host. The two need no shared filesystem:
before each job, RemoteHost.push copies the run's mounts to the GPU host with
rsync (only what changed, keeping modification times, so ninja on the GPU
host finds the JIT modules up to date), the worker runs there with docker,
and RemoteHost.pull copies the writable mounts back. The agent waits for its
buildrun command meanwhile, so the two copies never change at the same time.

A GPU's lock lives on the GPU host, where evaluation takes it too: an ssh
session holds it with flock for each job, so agents on any number of CPU
hosts and evaluation on the GPU host all queue on the same lock.

Requirements:
  - ssh from the CPU host to the GPU host without a password (a key);
  - docker without sudo on both hosts (docker group), as everywhere in
    this project;
  - rsync on both hosts, and passwordless sudo on both: the work
    directories belong to root, as the containers that write them run as
    root, so rsync (and mkdir, rm) runs under sudo at both ends;
  - the task's warmed image on both hosts (the CPU host for the agent's
    container, the GPU host for the workers).
"""

import contextlib
import hashlib
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path

from benchmark.core import PREFIX, Gpu, Host, LocalHost


class RemoteHost(Host):
    """The machine <destination> (user@host), reached over ssh with private
    key <key>. Every ssh gets the key explicitly: rsync runs under sudo, as
    root, whose ssh would not find a key in your home directory."""

    # Where runs keep their copies of the mounts on the GPU host.
    WORK = f"/var/tmp/{PREFIX}-work"
    LOCKED = "locked"  # printed by the lock holder once it has the lock

    def __init__(self, destination, key):
        self.destination = destination
        self.options = [
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={Path.home() / '.ssh/known_hosts'}",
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

    def push(self, run, mounts):
        """Raises CalledProcessError, with rsync's message as stderr."""
        there = {path: (self._path(run, here), readonly)
                 for path, (here, readonly) in mounts.items()}
        self.run([*self.SUDO, "mkdir", "-p",
                  *(remote for remote, _ in there.values())],
                 check=True, capture_output=True, text=True)
        for path, (here, _) in mounts.items():
            self._rsync(f"{here}/", f"{self.destination}:{there[path][0]}/")
        return there

    def pull(self, run, mounts):
        """Raises CalledProcessError, with rsync's message as stderr."""
        for here, readonly in mounts.values():
            if not readonly:
                remote = self._path(run, here)
                self._rsync(f"{self.destination}:{remote}/", f"{here}/")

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

    def _rsync(self, source, target):
        local_sudo = ([] if os.geteuid() == 0
                      else [*self.SUDO, "--preserve-env=SSH_AUTH_SOCK"])
        subprocess.run(
            [*local_sudo, "rsync", "-a", "--numeric-ids", "--delete",
             "-e", shlex.join(["ssh", *self.options]),
             "--rsync-path", shlex.join([*self.SUDO, "rsync"]),
             source, target],
            check=True, capture_output=True, text=True)


def add_gpu_args(ap):
    """--gpu and --gpu-host, for a runner's argparse parser."""
    ap.add_argument("--gpu", default="0",
                    help="the GPU's index on its host (default: 0)")
    ap.add_argument("--gpu-host", nargs=2, metavar=("USER@HOST", "SSH_KEY"),
                    help="run the GPU work on this machine over ssh, logging "
                         "in with this private key, instead of here")


def gpu_from_args(args):
    """The Gpu that add_gpu_args' options name."""
    host = RemoteHost(*args.gpu_host) if args.gpu_host else LocalHost()
    return Gpu(host, args.gpu)
