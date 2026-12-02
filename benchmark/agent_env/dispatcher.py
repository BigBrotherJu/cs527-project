"""Run commands on a GPU for an agent whose container has no GPU.

The agent works in a CPU container: it reads, edits and compiles there. To
run something on the GPU it prefixes the command with `buildrun` (the client
in bin/). The client builds the agent's tree in the CPU container, then sends
the command over a Unix socket to the run's dispatcher: a thread of the
agent's runner on the host, started by its Workspace (workspace.py). The
dispatcher waits for the GPU (one host-wide lock per GPU, so concurrent agents
queue and never overlap), runs the command in a fresh GPU worker container
that mounts the run's work directories, and sends back its output and exit
code. The GPU is a core.Gpu: on this host, or on another one over ssh
(core.RemoteHost), in which case its host gets a copy of the work
directories before each job and gives the writable ones back after it.

Protocol: one request per connection. The client sends one JSON line,
{"command": str, "cwd": str, "build_s": float}; the dispatcher answers with one
JSON line, {"output": str, "returncode": int}. A client that disconnects
before the answer aborts its command: the worker is removed.

A Policy decides what a request runs. GeneralPolicy runs any command, with
the GPU performance counters available for profilers; an experiment can
restrict this with a Policy of its own.
"""

import json
import select
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from benchmark.core import Container

MAX_OUTPUT = 1_000_000   # characters of output sent back (the tail)
SOCKET_NAME = "server.sock"


@dataclass
class Job:
    """What the worker runs for one request."""
    command: str                  # run with bash -lc in the worker
    cwd: str = Container.REPO_DIR  # in the worker; must be in a mount
    profiling: bool = True        # GPU performance counters (SYS_ADMIN)
    env: dict = field(default_factory=dict)     # extra environment variables
    log: dict = field(default_factory=dict)     # extra fields for the log


class Refused(Exception):
    """A request the policy does not run; its message goes to the agent."""


class Policy:
    """Turns a request into a Job, and the Job's output into the answer.
    One instance serves one run, so it may keep state across the run's
    requests (e.g. what it spent) and report it in metadata at the end."""

    # Mounts for every GPU worker but not the agent's container (container
    # path -> (host path, read-only)), e.g. tools the agent must not read.
    worker_mounts = {}

    def job(self, request):
        raise NotImplementedError

    def output(self, job, output, returncode):
        return output

    def metadata(self, out):
        """Fields this policy adds to the run's meta.json, given the run's
        output directory <out> once the run has ended. "policy_cost" is the
        dollars the policy itself spent (e.g. on model calls), added to the
        run's cost; "cost" and "agent_cost" are the run's own."""
        return {}


class GeneralPolicy(Policy):
    """Runs any command the agent passed to `buildrun`."""

    def job(self, request):
        return Job(command=request["command"], cwd=request["cwd"])


class Dispatcher:
    """Run <name>'s dispatcher: serves one request at a time on a Unix
    socket in a fresh directory (mount it into the agent's container),
    running each job on <gpu> from <image> with <mounts> (container path ->
    (path here, read-only)) and the policy's worker_mounts, and <env>, and
    logging one JSON line per request to <log_path>."""

    # Seconds a buildrun command may spend building the tree in the
    # agent's container, and running on the GPU. The agent's shell gives a
    # whole command longer (environment.timeout in the agent's config).
    BUILD_TIMEOUT = 1800
    GPU_TIMEOUT = 1800

    def __init__(self, policy, gpu, image, mounts, env, log_path, name):
        self.policy, self.gpu, self.image = policy, gpu, image
        self.env, self.log_path, self.name = env, log_path, name
        # Every worker's mounts, here and on the GPU's host (the same paths
        # if that is this host).
        self.mounts = {**mounts, **policy.worker_mounts}
        self.there = gpu.host.place(name, self.mounts)
        self.dir = None
        try:
            # Socket paths are limited to about 100 characters, so not under
            # the run's (possibly long) output directory.
            self.dir = Path(tempfile.mkdtemp(prefix="dispatcher-"))
            self.socket_path = self.dir / SOCKET_NAME
            self._count = 0
            server = self

            class Handler(socketserver.StreamRequestHandler):
                def handle(self):
                    server._handle(self.connection, self.rfile, self.wfile)

            self._server = socketserver.UnixStreamServer(
                str(self.socket_path), Handler)
            self._thread = threading.Thread(
                target=self._server.serve_forever, daemon=True)
        except BaseException:
            # The Workspace has no dispatcher to stop yet: undo place and
            # mkdtemp here.
            if self.dir:
                shutil.rmtree(self.dir, ignore_errors=True)
            gpu.host.clean(name)
            raise

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._server.shutdown()
        self._server.server_close()
        self.socket_path.unlink(missing_ok=True)
        self.dir.rmdir()
        self.gpu.host.clean(self.name)

    def _handle(self, conn, rfile, wfile):
        try:
            request = json.loads(rfile.readline())
            command = request["command"]
        except (ValueError, KeyError, TypeError):
            # no log for now
            return self._answer(wfile, "buildrun: bad request", 2)

        # rec is a dict for log content
        rec = {"command": command, "build_s": request.get("build_s")}

        try:
            output, returncode = self._serve(request, rec, conn)
        except Exception as e:  # noqa: BLE001
            # Whatever fails here (e.g. ssh taking the GPU lock, or a
            # summarizer's API call), buildrun still gets an answer and the
            # request is still logged.
            rec["error"] = repr(e)
            output, returncode = f"buildrun: {e!r}", 1

        self._log(rec, returncode)
        self._answer(wfile, output, returncode)

    def _serve(self, request, rec, conn):
        """Run <request> on the GPU, adding to its log record <rec>; returns
        (output, returncode) for buildrun."""
        try:
            job = self.policy.job(request)
            self._check_cwd(job)
        except Refused as e:
            rec["refused"] = str(e)
            return f"buildrun: {e}", 2
        # update rec with job
        rec.update(job.log)

        self._count += 1

        worker_name = f"{self.name}-gpu-{self._count}"
        output, returncode, times = self._run(job, lambda: _closed(conn),
                                              worker_name)
        # update rec with times from _run, rounded to 0.1 s
        rec.update({k: round(v, 1) for k, v in times.items()})

        output = self.policy.output(job, output, returncode)
        if not isinstance(output, str):
            raise TypeError(f"the policy's output is a "
                            f"{type(output).__name__}, not text")
        return output, returncode

    def _run(self, job, cancelled, worker_name):
        """Run <job> as container <worker_name> on the GPU; returns (output,
        returncode, seconds: sync_s copying to and from the GPU's host,
        wait_s waiting for the GPU, gpu_s on it)."""
        host = self.gpu.host
        start = time.time()

        try:
            host.push(self.name, self.mounts)
        except subprocess.CalledProcessError as e:
            return (f"buildrun: could not copy the work directories to "
                    f"{host}:\n{e.stderr}", 1,
                    {"sync_s": time.time() - start})
        sync = time.time() - start

        with self.gpu.lock() as waited:
            output, returncode, ran = self._run_worker(job, worker_name,
                                                       cancelled)

        start = time.time()
        try:
            host.pull(self.name, self.mounts)
        except subprocess.CalledProcessError as e:
            output += (f"\nbuildrun: could not copy the work directories "
                       f"back from {host}:\n{e.stderr}")
            returncode = returncode or 1
        sync += time.time() - start

        return output, returncode, {"sync_s": sync, "wait_s": waited,
                                    "gpu_s": ran}

    def _check_cwd(self, job):
        """Raise Refused unless the job's directory is in a mount, the only
        directories the workers share with the agent's container."""
        if not any(Path(job.cwd).is_relative_to(path)
                   for path in self.mounts):
            raise Refused(f"{job.cwd} is not on the GPU; run buildrun in "
                          f"{Container.REPO_DIR} or {Container.SCRATCH}")

    def _run_worker(self, job, name, cancelled):
        """Run <job> in worker container <name> on the GPU, with the run's
        mounts; returns (output, returncode, seconds). Stops early, with
        returncode 124, after GPU_TIMEOUT seconds or when cancelled() is
        true."""
        args = [*self.gpu.docker_args(), "--network", "none", "-w", job.cwd]
        for path, (source, readonly) in self.there.items():
            args += ["-v", f"{source}:{path}" + (":ro" if readonly else "")]
        for key, value in {**self.env, **job.env}.items():
            args += ["-e", f"{key}={value}"]
        if job.profiling:
            args += ["--cap-add", "SYS_ADMIN"]

        host = self.gpu.host
        with tempfile.TemporaryFile() as out:
            start = time.time()
            # bash as the entrypoint: the CUDA image's own prints a banner
            # into the output.
            proc = host.docker_popen(
                "run", "--rm", "--name", name, "--entrypoint", "bash", *args,
                self.image, "-lc", job.command,
                stdout=out, stderr=subprocess.STDOUT)
            stopped = None
            try:
                while True:
                    try:
                        proc.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if time.time() - start > self.GPU_TIMEOUT:
                        stopped = f"timed out after {self.GPU_TIMEOUT} s"
                    elif cancelled():
                        stopped = "cancelled: the client disconnected"
                    if stopped:
                        break
            finally:
                # Killing the docker client would leave the container (and
                # its kernel) running; remove it before releasing the GPU.
                host.docker("rm", "-f", name, capture_output=True,
                            check=False)
                proc.wait()
            out.seek(0)
            output = out.read().decode(errors="replace")
            returncode = proc.returncode
            if stopped:
                output += f"\nbuildrun: {stopped}\n"
                returncode = 124
            return output, returncode, time.time() - start

    def _answer(self, wfile, output, returncode):
        try:
            wfile.write(json.dumps({"output": output[-MAX_OUTPUT:],
                                    "returncode": returncode}).encode()
                        + b"\n")
        except OSError:
            pass  # the client is gone

    def _log(self, rec, returncode):
        rec["returncode"] = returncode
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _closed(conn):
    """Whether the client closed its end (it sends nothing after the
    request)."""
    readable, _, _ = select.select([conn], [], [], 0)
    if not readable:
        return False
    try:
        return conn.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True
