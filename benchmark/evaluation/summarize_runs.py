"""Summarize evaluated agent runs (runs.py): one row per run, then per
label (meta.json's "label").

    python3 -m benchmark.evaluation.summarize_runs <runs_dir> <eval_dir>

Per run: exit status, steps, tokens, cost in dollars (meta.json's cost: the
agent's model calls plus what the policy spent), wall time, correctness of
final.patch, speedup over the baseline (geomean over shapes of the median over
rounds, and the min) on the visible and hidden shapes, and the number of
shapes, visible or hidden, slower than the baseline (speedup below SLOWER).
Per label: runs, failed runs, correct runs, median speedups of the correct
runs, fast_1, the fraction of runs that are correct, faster than the baseline
on the visible shapes and slower on no shape, and the total and median cost of
its runs. Last, the total cost of all runs. A run whose meta.json records an
error failed (e.g. no image, or a model API error): it says nothing about the
agent, so it is not evaluated and is left out of runs, correct runs and
fast_1, though its cost counts. A run whose final.patch is empty is "no
change": 1.00x, not counted as correct. Prints Markdown; also writes
<eval_dir>/runs.csv.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

from benchmark.evaluation import verdict
from benchmark.evaluation.summarize_perf import load

# A shape is slower than the baseline below this speedup; the margin is above
# the noise of the medians over rounds.
SLOWER = 0.95


def speedups(perf, arm, shape_set, devices):
    """Per-shape baseline/arm time ratios, or None if the arm was not timed."""
    base = load(perf, "base", shape_set, devices)
    mine = load(perf, arm, shape_set, devices)
    if not mine:
        return None
    return [statistics.median(base[s]) / statistics.median(mine[s])
            for s in base if s in mine]


def fmt(x, spec=".2f"):
    return "-" if x is None else format(x, spec)


def main():
    runs_dir, eval_dir = Path(sys.argv[1]), Path(sys.argv[2])
    perf = eval_dir / "perf"
    devices = set()
    rows = []
    names = sorted(p.parent.name for p in runs_dir.glob("*/meta.json"))
    for name in ["ref"] + names:
        meta = (json.loads((runs_dir / name / "meta.json").read_text())
                if name != "ref" else {"label": "(reference)"})
        vis, hid = (speedups(perf, name, s, devices)
                    for s in ("visible", "hidden"))
        patch = runs_dir / name / "final.patch"
        failed = meta.get("error")
        unchanged = (name != "ref" and not failed
                     and not (patch.exists() and patch.read_text().strip()))
        if unchanged:
            vis = hid = [1.0]
        tokens = meta.get("tokens", {})
        if name == "ref":
            result = "correct"
        elif failed:
            result = f"failed: {failed}"
        elif unchanged:
            result = "no change"
        else:
            result = verdict(eval_dir / name)
        rows.append({
            # Runs from before labels have an arm instead.
            "run": name, "label": meta.get("label") or meta.get("arm"),
            "exit": meta.get("exit_status"),
            "steps": meta.get("steps"),
            "prompt_tokens": tokens.get("prompt_tokens"),
            "completion_tokens": tokens.get("completion_tokens"),
            "cost": meta.get("cost"),
            "wall_min": (round(meta["wall_seconds"] / 60, 1)
                         if "wall_seconds" in meta else None),
            "correctness": result,
            "visible_x": statistics.geometric_mean(vis) if vis else None,
            "visible_min_x": min(vis) if vis else None,
            "hidden_x": statistics.geometric_mean(hid) if hid else None,
            "hidden_min_x": min(hid) if hid else None,
            "slower_shapes": (sum(x < SLOWER for x in (vis or []) + (hid or []))
                              if vis or hid else None),
        })
    if len(devices) > 1:
        sys.exit("perf results come from more than one device: "
                 f"{sorted(map(str, devices))}")

    with open(eval_dir / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"device: {devices.pop() if devices else 'unknown'}\n")
    print("| run | label | exit | steps | tokens in/out | cost $ | wall min "
          "| correctness | visible x | visible min x | hidden x "
          "| hidden min x | slower shapes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        tok = (f"{fmt(r['prompt_tokens'], ',')}/"
               f"{fmt(r['completion_tokens'], ',')}")
        print(f"| {r['run']} | {r['label']} | {r['exit'] or '-'} | "
              f"{fmt(r['steps'], 'd')} | {tok} | {fmt(r['cost'])} | "
              f"{fmt(r['wall_min'], '.1f')} | "
              f"{r['correctness']} | {fmt(r['visible_x'])} | "
              f"{fmt(r['visible_min_x'])} | {fmt(r['hidden_x'])} | "
              f"{fmt(r['hidden_min_x'])} | {fmt(r['slower_shapes'], 'd')} |")

    print("\n| label | runs | failed | correct | median visible x "
          "| median hidden x | fast_1 | total $ | median $ |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label in dict.fromkeys(r["label"] for r in rows if r["run"] != "ref"):
        mine = [r for r in rows if r["label"] == label]
        # Failed runs say nothing about the agent: counted apart, and out of
        # the rates. Their cost was spent all the same.
        failed = [r for r in mine if r["correctness"].startswith("failed")]
        counted = [r for r in mine if r not in failed]
        ok = [r for r in counted
              if r["correctness"] == "correct" and r["visible_x"] is not None]
        med = lambda k: statistics.median(r[k] for r in ok) if ok else None
        fast = (sum(r["visible_x"] > 1 and r["slower_shapes"] == 0
                    for r in ok) / len(counted) if counted else None)
        costs = [r["cost"] for r in mine if r["cost"] is not None]
        print(f"| {label} | {len(counted)} | {len(failed)} | {len(ok)} | "
              f"{fmt(med('visible_x'))} | {fmt(med('hidden_x'))} | "
              f"{fmt(fast)} | {fmt(sum(costs) if costs else None)} | "
              f"{fmt(statistics.median(costs) if costs else None)} |")

    costs = [r["cost"] for r in rows if r["cost"] is not None]
    print(f"\ntotal cost of the runs: ${sum(costs):.2f}")


if __name__ == "__main__":
    main()
