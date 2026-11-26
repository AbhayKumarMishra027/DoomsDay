"""Paired model selection and evaluation on separate procedural and public map families."""
import argparse
import json
from pathlib import Path
import time

from doom_env.wrapper import IWAD
import numpy as np
import torch

from submission.policy import load_policy
from training.diverse import scenarios
from training.train import evaluate

METRICS = ("exit", "survival", "coverage", "kills", "keys", "doors", "unlocks", "damage", "proxy")


def paired_intervals(baseline, candidate):
    groups = {}
    for before, after in zip(baseline, candidate, strict=True):
        keys = ("map", "map_name", "seed")
        if any(before[k] != after[k] for k in keys):
            raise ValueError("Trajectories are not paired")
        key = before["map"], before["map_name"]
        groups.setdefault(key, []).append([after[k] - before[k] for k in METRICS])
    changes = np.array([np.mean(rows, axis=0) for rows in groups.values()])
    rng = np.random.default_rng(321)
    draws = rng.integers(len(changes), size=(2000, len(changes)))
    low, high = np.quantile(changes[draws].mean(axis=1), (.025, .975), axis=0)
    return {name: {"mean": float(avg), "bootstrap_95": [float(lo), float(hi)]}
            for name, avg, lo, hi in zip(METRICS, changes.mean(axis=0), low, high)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--candidate", action="append", required=True, help="label=path")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Reuse the first model from a paired comparison")
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = (41,) if args.split == "dev" else (41, 97)
    procedural = list(scenarios(args.split, args.output.with_suffix(".maps")))
    public = [(5, Path(IWAD), name) for name in
              (("MAP07", "MAP08") if args.split == "dev" else ("MAP01", "MAP02", "MAP03", "MAP04"))]
    results = {}
    first = None
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if reference["split"] != args.split or tuple(reference["seeds"]) != seeds:
            parser.error("reference split and seeds must match")
        label, first = next(iter(reference["models"].items()))
        results[label] = first
    for spec in args.candidate:
        label, path = spec.split("=", 1)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        policy = load_policy(checkpoint)
        temperature = checkpoint.get("temperature", 0.0)
        result = {}
        start = time.perf_counter()
        for family, maps, ticks in (("procedural", procedural, 2400), ("freedoom", public, 4200)):
            proxy, rows = evaluate(policy, "cpu", maps, seeds, temperature, ticks_override=ticks)
            summary = {k: float(np.mean([row[k] for row in rows])) for k in METRICS}
            summary.update(weighted_proxy=proxy, episodes=len(rows),
                           mean_ms=float(np.mean([row["mean_ms"] for row in rows])))
            result[family] = dict(summary=summary, rows=rows)
            if first:
                result[family]["paired_delta"] = paired_intervals(first[family]["rows"], rows)
        result["seconds"] = time.perf_counter() - start
        result["checkpoint_update"] = checkpoint["update"]
        result["score"] = (result["freedoom"]["summary"]["weighted_proxy"] * .65
                           + result["procedural"]["summary"]["weighted_proxy"] * .35)
        results[label] = result
        if first is None:
            first = result
        print(label, {k: result[k]["summary"] for k in ("procedural", "freedoom")},
              "score", round(result["score"], 2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(split=args.split, seeds=seeds, models=results),
                                     indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
