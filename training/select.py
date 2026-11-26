"""Select deployment weights on development maps before opening the final test split."""
import argparse
import json
from pathlib import Path

import torch

from submission.policy import PolicyBlend, load_policy
from training.maps import ROOT, scenarios
from training.train import WEIGHTS, evaluate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recurrent", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--alternate", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "selection" / "best.pt")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(WEIGHTS.parent):
        parser.error("select to a candidate path first; the deployed checkpoint is reserved")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    checkpoints = {
        label: torch.load(path, map_location=device, weights_only=True)
        for label, path in (("recurrent", args.recurrent), ("control", args.control),
                            ("alternate", args.alternate))
    }
    maps = list(scenarios("holdout"))
    reports = []
    best_score = -float("inf")
    best_checkpoint = None

    def score(label, checkpoint):
        nonlocal best_score, best_checkpoint
        model = load_policy(checkpoint)
        temperature = checkpoint["temperature"]
        proxy, rows = evaluate(model, device, maps, temperature=temperature, selection=True)
        eligible = label != "control"
        reports.append(dict(label=label, eligible=eligible, proxy=proxy, temperature=temperature,
                            update=checkpoint["update"], members=checkpoint.get("members", []),
                            episodes=rows))
        if eligible and proxy > best_score:
            best_score = proxy
            best_checkpoint = dict(checkpoint, proxy=proxy, selection=label)
        print(label, "development proxy", round(proxy, 3), flush=True)

    for label, checkpoint in checkpoints.items():
        score(label, dict(checkpoint, temperature=checkpoint.get("temperature", 0.0)))

    recurrent_label = max(("recurrent", "alternate"), key=lambda label: next(
        row["proxy"] for row in reports if row["label"] == label
    ))
    pair = [checkpoints[recurrent_label], checkpoints["control"]]
    architectures = [checkpoint["architecture"] for checkpoint in pair]
    for recurrent_weight in (0.25, 0.50, 0.75):
        weights = [recurrent_weight, 1 - recurrent_weight]
        architecture = dict(architectures=architectures, weights=weights)
        model = PolicyBlend(**architecture)
        for member, checkpoint in zip(model.members, pair):
            member.load_state_dict(checkpoint["model"])
        members = [dict(run=label, update=checkpoint["update"], weight=weight)
                   for label, checkpoint, weight in zip((recurrent_label, "control"), pair, weights)]
        score(f"blend-{recurrent_weight:.2f}",
              dict(architecture=architecture, model=model.state_dict(), temperature=0.75,
                   update=max(checkpoint["update"] for checkpoint in pair), members=members))
    save(args.output, best_checkpoint)
    args.report.write_text(json.dumps(dict(selected=best_checkpoint["selection"], candidates=reports),
                                     indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
