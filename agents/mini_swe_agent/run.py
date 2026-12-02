"""Run one mini-swe-agent attempt at a task: the benchmark's reference agent.

    python3 -m agents.mini_swe_agent.run <task_id> <out_dir>
        [-c SPEC ...] [--gpu N] [--gpu-host USER@HOST SSH_KEY] [options]

The model is queried from the host. The agent works in the benchmark's agent
environment (benchmark.agent_env.workspace): its commands run with docker
exec in an offline CPU container, where it reads, edits and compiles, and
anything that needs the GPU it runs with `buildrun`. It can run any command
on the GPU, profilers included.

Everything about mini-swe-agent (agent, model, environment) comes from
config.yaml, overridden by -c specs as with mini's own -c: more yaml files
or key=value, e.g. -c model.model_name=... -c agent.step_limit=50. The
command line has only what the benchmark decides: the GPU, the work
directories and the label.

Experiments can also start a run from Python with run_agent(), which takes
the config, the dispatcher's policy, the task text and extra commands for
the agent's PATH.

<out_dir> gets:
  trajectory.json   mini-swe-agent's trajectory
  steps/NNN.patch   the repo diff after step NNN, whenever it changed
  final.patch       the repo diff when the run ended: what evaluation scores
  buildrun_calls.jsonl  one line per buildrun command: build, queue and
                    GPU seconds
  config.yaml       the merged mini-swe-agent config of the run
  meta.json         label, model, steps, tokens, cost, wall time, exit
                    status, GPU use and the version of this code
  work/             the work directories while the run lasts (--keep-work
                    keeps them)
"""

import argparse
import json
import time
from pathlib import Path

import yaml
from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge

from benchmark.core import Container, Gpu, Task
from benchmark.agent_env.dispatcher import GeneralPolicy
from benchmark.agent_env.workspace import Workspace, buildrun_text, code_version

CONFIG = Path(__file__).resolve().parent / "config.yaml"


class _BlockDumper(yaml.SafeDumper):
    """Writes multi-line strings (the templates) as | blocks."""


_BlockDumper.add_representer(str, lambda dumper, text: dumper.represent_scalar(
    "tag:yaml.org,2002:str", text, style="|" if "\n" in text else None))


def load_config(*specs):
    """config.yaml merged with <specs> in order, as mini's -c: yaml files or
    key=value."""
    return recursive_merge(*(get_config_from_spec(str(spec))
                             for spec in (CONFIG, *specs)))


class SnapshotAgent(DefaultAgent):
    """DefaultAgent that saves the repo diff after every step that changed
    it."""

    def __init__(self, *args, ws, steps_dir, **kwargs):
        super().__init__(*args, **kwargs)
        self.ws, self.steps_dir = ws, steps_dir
        self.last_diff = ""

    def step(self):
        try:
            return super().step()
        finally:
            diff = self.ws.diff(self.env.container_id)
            if diff is not None and diff != self.last_diff:
                (self.steps_dir / f"{self.n_calls:03d}.patch").write_text(diff)
                self.last_diff = diff


def token_usage(messages):
    """Model tokens summed over every response the run received, including
    the prompt tokens served from the provider's cache and the reasoning
    tokens (billed as completion tokens), where the provider reports them."""
    total = {"prompt_tokens": 0, "cached_prompt_tokens": 0,
             "completion_tokens": 0, "reasoning_tokens": 0}
    for m in messages:
        usage = m.get("extra", {}).get("response", {})
        usage = (usage.get("usage") if isinstance(usage, dict)
                 else None) or {}
        prompt = usage.get("prompt_tokens_details") or {}
        completion = usage.get("completion_tokens_details") or {}
        total["prompt_tokens"] += usage.get("prompt_tokens") or 0
        total["completion_tokens"] += usage.get("completion_tokens") or 0
        total["cached_prompt_tokens"] += prompt.get("cached_tokens") or 0
        total["reasoning_tokens"] += completion.get("reasoning_tokens") or 0
    return total


def run_agent(task, gpu, out, config, *, label="agent", policy=None,
              task_text=None, bins=(), keep_work=False, meta_extra=None):
    """Run one attempt at <task>, with the GPU work on <gpu> (a core.Gpu,
    here or on another host), into <out>; return its meta.json.

    config: mini-swe-agent's config (load_config).
    task_text: {{task}} in the templates (default: TASK.md and how to run on
      a GPU).
    policy, bins, keep_work: see Workspace.
    """
    ws = Workspace(task, gpu, out, policy=policy, bins=bins,
                   keep_work=keep_work)
    steps_dir = ws.out / "steps"
    steps_dir.mkdir(exist_ok=False)  # never overwrite a run
    (ws.out / "config.yaml").write_text(
        yaml.dump(config, Dumper=_BlockDumper, sort_keys=False))
    if task_text is None:
        task_text = ws.task.prompt + buildrun_text(ws.task)
    env = agent = error = None
    start = time.time()
    try:
        with ws:
            try:
                # What the run decides, on top of the config. Login shells
                # may reorder PATH, so it is set again before every command:
                # the placeholders must come before the real pytest.
                environment = config["environment"]
                env = get_environment({
                    **environment, "image": ws.image,
                    "cwd": Container.REPO_DIR,
                    "run_args": ["--rm", *ws.docker_args()],
                    "interpreter": ["bash", "-lc",
                                    f'export PATH="{ws.path}:$PATH"; '
                                    'eval "$1"', "bash"],
                    "env": {**environment.get("env", {}), **ws.env}},
                    default_type="docker")
                # mini's get_model picks the model class and, e.g., prompt
                # caching for Claude models. The agent is built directly:
                # get_agent deep-copies its config, and SnapshotAgent needs
                # the live workspace.
                agent = SnapshotAgent(
                    get_model(config=config["model"]), env,
                    ws=ws, steps_dir=steps_dir, **{
                        **config["agent"],
                        "output_path": ws.out / "trajectory.json"})
                agent.run(task_text)
            finally:
                # Remove the container now (cleanup() only stops it in the
                # background); the workspace then takes final.patch.
                if env and env.container_id:
                    ws.local.docker("rm", "-f", env.container_id,
                                    capture_output=True, check=False)
    except BaseException as e:
        # The run failed (e.g. no image, docker or ssh down, a model API
        # error): meta.json says so, apart from an agent's own outcome.
        error = repr(e)
        raise
    finally:
        meta = record(ws, agent, label, config, time.time() - start,
                      meta_extra, error)
    return meta


def record(ws, agent, label, config, wall, meta_extra, error=None):
    """Write meta.json for a finished run, or a failed one: <error> is then
    what failed, and the run says nothing about the agent."""
    task, out = ws.task, ws.out
    model = config["model"]
    messages = agent.messages if agent else []
    exit_status = (messages[-1].get("extra", {}).get("exit_status")
                   if messages else None)
    try:
        policy_meta = ws.policy.metadata(out)
    except Exception as e:  # noqa: BLE001
        # A policy's bug must not lose the run's meta.json.
        policy_meta = {"metadata_error": repr(e)}
    agent_cost = agent.cost if agent else 0
    policy_cost = policy_meta.get("policy_cost", 0)
    meta = {
        "label": label, "task": task.id, "model": model["model_name"],
        "reasoning_effort":
            model.get("model_kwargs", {}).get("reasoning_effort"),
        "image": ws.image, "gpu": ws.gpu.index,
        "compute_cap": ws.gpu.compute_cap, "gpu_host": str(ws.gpu.host),
        "mini_swe_agent": __version__, "code_version": code_version(),
        "step_limit": config["agent"].get("step_limit"),
        "steps": agent.n_calls if agent else 0,
        "tokens": token_usage(messages),
        "wall_seconds": round(wall), "exit_status": exit_status,
        "error": error,
        "snapshots": len(list((out / "steps").glob("*.patch"))),
        **ws.usage(),
        **policy_meta,
        # In dollars: the model's calls for the agent, plus what the policy
        # spent itself (Policy.metadata).
        "cost": agent_cost + policy_cost, "agent_cost": agent_cost,
        "policy_cost": policy_cost,
        **(meta_extra or {}),
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=1, default=str) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("-c", "--config", action="append", default=[],
                    metavar="SPEC",
                    help="mini-swe-agent config on top of config.yaml, as "
                         "mini's -c: a yaml file or key=value; repeatable")
    ap.add_argument("--label", default="agent",
                    help="groups runs in evaluation summaries")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the work directories after the run")
    Gpu.add_args(ap)
    a = ap.parse_args()
    gpu = Gpu.from_args(a)
    meta = run_agent(Task(a.task_id), gpu, a.out_dir,
                     load_config(*a.config), label=a.label,
                     policy=GeneralPolicy(), keep_work=a.keep_work)
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
