"""Collect teacher trajectories and clone behavior using only the inference contract."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from submission.policy import HEAD_SIZES, SpatialPolicy, pack
from training.check_maps import mechanical_exit
from training.skills import scenarios
from training.train import save


def episode(spec):
    task, _, seed, path, plan = spec
    frames, buttons, phases = [], [], []

    def record(obs, action, phase):
        frames.append(obs)
        buttons.append(action)
        phases.append(phase)

    try:
        state = mechanical_exit(path, plan, record=record, combat=task == "combat", seed=seed)
    except (RuntimeError, AssertionError) as exc:
        return task, None, dict(map=path.name, success=False, error=str(exc), decisions=len(frames))
    return task, encode_demos(frames, buttons, phases), dict(
        map=path.name, success=True, decisions=len(frames), kills=state["kills"],
        damage=state["damage_taken"], keys=int(state["keys"].sum()),
    )


def encode_demos(frames, buttons, phases, previous_actions=None, include_pixels=True):
    fields = [field.numpy() for field in pack(frames, "cpu", "rgbd" if include_pixels else None)]
    if not include_pixels:
        fields.append(np.zeros((len(frames), 1, 1, 4), dtype=np.uint8))
    buttons = np.stack(buttons)
    previous = (np.concatenate((np.zeros_like(buttons[:1]), buttons[:-1]))
                if previous_actions is None else np.stack(previous_actions))
    labels = np.where(buttons[:, :6:2], 1, np.where(buttons[:, 1:6:2], 2, 0))
    labels = np.concatenate((labels, buttons[:, 6:]), 1).astype(np.int64)
    interaction = np.zeros(len(labels), dtype=np.int64)
    for index in np.flatnonzero(buttons[:, 7]):
        interaction[max(0, index - 4):index + 1] = min(phases[index], 2)
    return (*fields, previous, labels, interaction)


def collect(args):
    start = time.perf_counter()
    args.run.mkdir(parents=True, exist_ok=True)
    events = []
    for split, count in (("train", args.count), ("dev", args.dev_count)):
        specs = list(scenarios(split, args.run / "maps", count))
        batches = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task, batch, result in pool.map(episode, specs):
                events.append(dict(split=split, task=task, **result))
                if batch is not None:
                    batches.append(batch)
        if not batches:
            raise RuntimeError(f"No successful demonstrations for {split}")
        arrays = [np.concatenate(columns) for columns in zip(*batches)]
        np.savez(args.run / f"{split}.npz", *arrays)
        print(split, "successful", len(batches), "/", len(specs), "decisions", len(arrays[0]), flush=True)
    summary = dict(seconds=time.perf_counter() - start, episodes=events)
    (args.run / "teacher.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def data(path, visual):
    with np.load(path, allow_pickle=False) as raw:
        fields = [torch.from_numpy(raw[f"arr_{i}"]) for i in range(6)]
        if visual:
            pixels = raw["arr_6"]
            fields.append(torch.from_numpy(pixels if visual == "rgbd" else pixels[..., :3].copy()))
        return fields, torch.from_numpy(raw["arr_7"]).float(), torch.from_numpy(raw["arr_8"]), torch.from_numpy(raw["arr_9"])


def fit(args):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    architecture = dict(recurrent=False)
    if args.visual:
        architecture["visual"] = args.visual
    policy = SpatialPolicy(**architecture)
    if args.init_weights:
        initial = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if initial["architecture"] != architecture:
            raise ValueError("Imitation checkpoint architecture mismatch")
        policy.load_state_dict(initial["model"])
    cue = torch.nn.Linear(96, 3)
    optimizer = torch.optim.AdamW([*policy.parameters(), *cue.parameters()], lr=.001)
    train = data(args.run / "train.npz", args.visual)
    if args.extra_demos:
        extra = data(args.extra_demos, args.visual)
        train = ([torch.cat(pair) for pair in zip(train[0], extra[0], strict=True)],
                 *(torch.cat(pair) for pair in zip(train[1:], extra[1:], strict=True)))
    dev = data(args.run / "dev.npz", args.visual)
    class_weights = []
    for i, size in enumerate(HEAD_SIZES):
        frequency = train[2][:, i].bincount(minlength=size).float().clamp_min(1)
        class_weights.append((frequency.max() / frequency).pow(.35).clamp_max(4))
    history = []
    best = float("inf")

    def loss_batch(dataset, indices):
        fields, previous, labels, interaction = dataset
        logits, _, hidden = policy([field[indices] for field in fields], previous[indices],
                                   policy.initial(len(indices), "cpu"))
        losses = [F.cross_entropy(head, labels[indices, i], weight=class_weights[i])
                  for i, head in enumerate(logits)]
        aux = F.cross_entropy(cue(hidden), interaction[indices],
                             weight=torch.tensor([1., 4., 4.]))
        return torch.stack(losses).mean() + args.aux * aux

    for epoch in range(1, args.epochs + 1):
        policy.train()
        current = []
        for indices in torch.randperm(len(train[1])).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_batch(train, indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            current.append(float(loss.detach()))
        policy.eval()
        with torch.no_grad():
            validation = float(np.mean([float(loss_batch(dev, idx))
                                        for idx in torch.arange(len(dev[1])).split(args.batch)]))
        report = dict(epoch=epoch, train_loss=float(np.mean(current)), dev_loss=validation,
                      seconds=time.perf_counter() - start)
        history.append(report)
        print(report, flush=True)
        if validation < best:
            best = validation
            save(args.output, dict(model=policy.state_dict(), architecture=architecture,
                                   update=epoch, temperature=.55))
    args.output.with_suffix(".json").write_text(json.dumps(dict(
        visual=args.visual, aux=args.aux, seed=args.seed, train_decisions=len(train[1]),
        dev_decisions=len(dev[1]), extra_demos=str(args.extra_demos) if args.extra_demos else None,
        init_weights=str(args.init_weights) if args.init_weights else None, epochs=history),
        indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    recording = sub.add_parser("collect")
    recording.add_argument("--run", type=Path, required=True)
    recording.add_argument("--count", type=int, default=12)
    recording.add_argument("--dev-count", type=int, default=3)
    recording.add_argument("--workers", type=int, default=4)
    learning = sub.add_parser("fit")
    learning.add_argument("--run", type=Path, required=True)
    learning.add_argument("--output", type=Path, required=True)
    learning.add_argument("--visual", choices=("rgb", "rgbd"))
    learning.add_argument("--aux", type=float, default=.1)
    learning.add_argument("--epochs", type=int, default=18)
    learning.add_argument("--batch", type=int, default=128)
    learning.add_argument("--threads", type=int, default=2)
    learning.add_argument("--seed", type=int, default=321)
    learning.add_argument("--extra-demos", type=Path)
    learning.add_argument("--init-weights", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        from training.train import WEIGHTS

        if args.output.resolve().is_relative_to(WEIGHTS.parent):
            parser.error("use an isolated candidate output")
        fit(args)


if __name__ == "__main__":
    main()
