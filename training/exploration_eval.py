"""Measure visit behavior with fixed map, seed and tic budgets."""
import argparse
import json
from pathlib import Path
import time

from doom_env.wrapper import IWAD
import numpy as np
import torch

from submission.policy import load_policy
from training.diagnose import revisit_context, trace
from training.diverse import scenarios

SEEDS = (41, 97)


def summarize(rows):
    summary = {name: float(np.mean([row[name] for row in rows])) for name in
               ("exit", "coverage", "survival", "kills", "keys", "doors", "unlocks", "mean_ms")}
    totals = {name: sum(row["counters"].get(name, 0) for row in rows) for name in
              ("revisited_entries", "cell_entries", "near_door", "door_approaches",
               "near_door_use", "door_use_successes")}
    summary.update(episodes=len(rows), **totals,
                   revisit_rate=totals["revisited_entries"] / max(1, totals["cell_entries"]),
                   door_use_rate=(totals["door_use_successes"] / totals["near_door_use"]
                                  if totals["near_door_use"] else None),
                   no_progress_rate=sum(row["revisit"]["no_progress_within_window"] for row in rows)
                   / max(1, sum(row["revisit"]["eligible_revisits"] for row in rows)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path)
    mode.add_argument("--saved-trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    if args.saved_trace:
        data = json.loads(args.saved_trace.read_text(encoding="utf-8"))
        rows = []
        for row in data["episodes"]:
            trajectory = row["trajectory"]
            rows.append(dict(map=row["map"], seed=row["seed"], turns=row["counters"]["TURN_LEFT"]
                             + row["counters"]["TURN_RIGHT"], decisions=row["decisions"],
                             turn_without_move=row["counters"]["turn_without_move"],
                             **revisit_context(trajectory, row.get("initial_cell"))))
        result = dict(episodes=rows)
    else:
        torch.set_num_threads(1)
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        policy = load_policy(checkpoint)
        temperature = checkpoint.get("temperature", 0.0)
        generated = [f"{path}#MAP01" for _, path in scenarios("test", args.output.with_suffix(".maps"))]
        public = [f"{IWAD}#MAP0{index}" for index in range(1, 5)]
        result = dict(update=checkpoint["update"], temperature=temperature)
        for family, maps, ticks in (("procedural", generated, 2400), ("freedoom", public, 4200)):
            rows = []
            for spec in maps:
                for seed in SEEDS:
                    row = trace(policy, temperature, spec, seed, ticks)
                    row.pop("trajectory")
                    row["revisit_rate"] = row["counters"]["revisited_entries"] / max(
                        1, row["counters"]["cell_entries"])
                    rows.append(row)
            summary = summarize(rows)
            result[family] = dict(summary=summary, rows=rows, tick_cap=ticks, seeds=SEEDS)
            print(family, json.dumps(summary), flush=True)
    result["seconds"] = time.perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
