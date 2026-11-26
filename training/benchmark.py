"""Score neural weights on disjoint maps and write per-episode metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from submission.policy import load_policy
from training.maps import scenarios
from training.train import WEIGHTS, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--split", choices=("holdout", "test", "diverse-dev", "diverse-test"), default="test")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--map", action="append", help="Public WADs, optionally path.wad#MAP02")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--temperature", type=float, help="Override checkpoint action temperature")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(321)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    policy = load_policy(checkpoint)
    maps = []
    for spec in args.map or []:
        path, _, map_name = spec.partition("#")
        maps.append((5, Path(path), map_name or "MAP01"))
    if not maps:
        if args.split.startswith("diverse-"):
            from training.diverse import scenarios as diverse_scenarios
            from training.maps import ROOT

            maps = list(diverse_scenarios(args.split.removeprefix("diverse-"), ROOT / "runs" / "eval-maps"))
        else:
            maps = list(scenarios(args.split))
    temperature = checkpoint.get("temperature", 0.0) if args.temperature is None else args.temperature
    if temperature < 0 or not np.isfinite(temperature):
        parser.error("--temperature must be finite and nonnegative")
    proxy, rows = evaluate(policy, torch.device("cpu"), maps, args.seed or (41,), temperature,
                           ticks_override=args.ticks)
    fields = ("exit", "survival", "keys", "doors", "unlocks", "kills", "damage", "coverage",
              "ticks", "reward", "stuck", "mean_ms")
    summary = {field: float(np.mean([row[field] for row in rows])) for field in fields}
    summary.update(proxy=proxy, episodes=len(rows), max_ms=max(r["max_ms"] for r in rows),
                   parameters=sum(p.numel() for p in policy.parameters()),
                   checkpoint_bytes=args.weights.stat().st_size, update=checkpoint["update"],
                   members=checkpoint.get("members", []),
                   selection=checkpoint.get("selection", "standalone"))
    report = dict(summary=summary, episodes=rows, split="custom" if args.map else args.split,
                  temperature=temperature)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
