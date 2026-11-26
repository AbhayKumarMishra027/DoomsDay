"""Paired skill and transfer evaluations under several public-priority score proxies."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from doom_env.wrapper import IWAD
import numpy as np
import torch

from submission.policy import load_policy
from training.diagnose import trace
from training.diverse import layout
from training.maps import write_map
from training.skills import scenarios

# Each profile makes the exit the largest event. These are stress-test assumptions.
PROFILES = {
    "completion": (100, 10, 12, 4, 12, 3, 3, 5),
    "progression": (100, 24, 26, 10, 16, 4, 6, 8),
    "combat_exploration": (100, 12, 16, 6, 35, 9, 12, 12),
}


def score(row, profile, ticks):
    exit_value, key, unlock, door, area, kill, dead, damage = profile
    timely = max(0, 1 - row["ticks"] / ticks)
    efficiency = (timely + min(100, max(0, row["health"])) / 100) * 2
    return (row["exit"] * (exit_value + efficiency) + key * row["keys"]
            + unlock * row["unlocks"] + door * row["geometry"]["doors_visited"]
            + area * min(60, row["coverage"]) / 60 + kill * row["kills"]
            - dead * (1 - row["survival"]) - damage * row["damage"] / 100)


def summarize(rows):
    fields = ("exit", "survival", "keys", "doors", "unlocks", "coverage", "kills",
              "damage", "ticks", "health", "mean_ms", "doors_traversed")
    result = {field: float(np.mean([row[field] for row in rows])) for field in fields}
    result["score"] = {name: float(np.average([row["scores"][name] for row in rows],
                                              weights=[row["tier"] for row in rows]))
                       for name in PROFILES}
    result["episodes"] = len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--candidate", action="append", required=True, help="label=weights.pt[@temperature]")
    parser.add_argument("--count", type=int, default=2, help="Maps per skill category")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--gauntlet", action="store_true", help="Add four separately seeded mixed-skill test layouts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gauntlet and args.split != "test":
        parser.error("gauntlet maps are reserved for the final test")
    torch.set_num_threads(1)
    seeds = args.seed or ([41] if args.split == "dev" else [41, 97])
    specs = [(task, tier, f"{path}#MAP01", 1400) for task, tier, _, path, _ in
             scenarios(args.split, args.output.with_suffix(".maps"), args.count)]
    if args.public:
        levels = ("MAP07", "MAP08") if args.split == "dev" else ("MAP09", "MAP10", "MAP13", "MAP14")
        specs.extend(("public", 4, f"{IWAD}#{name}", 4200) for name in levels)
    if args.gauntlet:
        for index in range(4):
            seed = 97000 + index
            plan = layout("test", 5, seed, index)
            path = write_map(args.output.with_suffix(".maps") / f"skill-test-gauntlet-{index}.wad",
                             5, seed, plan)
            specs.append(("gauntlet", 4, f"{path}#MAP01", 2400))
    result = dict(split=args.split, seeds=seeds, profiles=PROFILES, models={})
    for candidate in args.candidate:
        label, spec = candidate.split("=", 1)
        path, _, override = spec.partition("@")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        policy = load_policy(checkpoint)
        temperature = float(override) if override else checkpoint.get("temperature", 0.0)
        start = time.perf_counter()
        rows, groups = [], defaultdict(list)
        for task, tier, target, ticks in specs:
            for seed in seeds:
                row = trace(policy, temperature, target, seed, ticks)
                row.pop("trajectory")
                row.update(task=task, tier=tier, tick_cap=ticks,
                           doors_traversed=row["geometry"]["doors_visited"])
                row["scores"] = {name: score(row, weights, ticks) for name, weights in PROFILES.items()}
                rows.append(row)
                groups[task].append(row)
        metrics = dict(summary=summarize(rows), tasks={task: summarize(group) for task, group in groups.items()},
                       tiers={tier: summarize([row for row in rows if row["tier"] == tier])
                              for tier in sorted({row["tier"] for row in rows})},
                       rows=rows, seconds=time.perf_counter() - start, temperature=temperature,
                       checkpoint_update=checkpoint["update"])
        result["models"][label] = metrics
        print(label, json.dumps(metrics["summary"]), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
