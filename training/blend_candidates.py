"""Compose fixed-weight neural ensemble candidates without changing any source weights."""
import argparse
from pathlib import Path

import torch

from submission.policy import PolicyBlend, SpatialPolicy, load_policy
from training.train import WEIGHTS, save


def blend(release, learner, fraction):
    original = load_policy(release)
    trained = load_policy(learner)
    if not isinstance(original, PolicyBlend) or not isinstance(trained, SpatialPolicy) or trained.visual:
        raise ValueError("This comparison expects the release blend and a telemetry-only learner")
    architectures = [*release["architecture"]["architectures"], learner["architecture"]]
    weights = [weight * (1 - fraction) for weight in original.weights] + [fraction]
    model = PolicyBlend(architectures, weights)
    for destination, source in zip(model.members, [*original.members, trained], strict=True):
        destination.load_state_dict(source.state_dict())
    return dict(model=model.state_dict(), architecture=dict(architectures=architectures, weights=weights),
                update=learner["update"], temperature=release["temperature"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    release = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    learner = torch.load(args.learner, map_location="cpu", weights_only=True)
    for fraction in (.25, .50):
        save(args.output / f"blend-{round(100 * fraction):02}.pt", blend(release, learner, fraction))


if __name__ == "__main__":
    main()
