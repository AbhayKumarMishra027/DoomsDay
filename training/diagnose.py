"""Training-side trajectory diagnostics on public Freedoom levels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from doom_env import make_env
from doom_env.spaces import BUTTONS, RAY_RANGE
from doom_env.wrapper import IWAD
import numpy as np
import torch

from submission.policy import choose, decode, load_policy, pack
from training.rewards import Episode, RewardConfig


def geometry_summary(env, trajectory):
    points = np.asarray([step[1:3] for step in trajectory])
    x, y = points[:, 0, None], points[:, 1, None]
    sectors = env.sector_polygons()
    visited = set()
    for index, lines in sectors:
        x0, y0, x1, y1 = lines.T
        dy = y1 - y0
        crossings = ((y0 > y) != (y1 > y)) & (
            x < x0 + (x1 - x0) * (y - y0) / np.where(dy, dy, 1)
        )
        if np.any(crossings.sum(axis=1) % 2):
            visited.add(index)
    doors = env.mapinfo.door_sectors.keys()
    return dict(sectors=len(sectors), doors=len(doors), visited=len(visited),
                doors_visited=len(visited & doors))


def revisit_context(trajectory, initial_cell=None, window=32):
    """Describe revisits without treating every return as wasted movement."""
    last = tuple(initial_cell) if initial_cell is not None else None
    previous = None
    seen = {last} if last is not None else set()
    revisits, progress = [], []
    for i, row in enumerate(trajectory):
        cell = tuple(row[12:14]) if len(row) >= 14 else (int(row[1] // 64), int(row[2] // 64))
        if row[9] or (len(row) >= 12 and row[11]) or cell not in seen:
            progress.append(i)
        if cell != last:
            if cell in seen and i + window < len(trajectory):
                revisits.append((i, cell == previous))
            seen.add(cell)
            previous, last = last, cell
    meaningful = sum(any(start <= step <= start + window for step in progress)
                     for start, _ in revisits)
    longest = max(np.diff([-1, *progress, len(trajectory)])) - 1
    return dict(eligible_revisits=len(revisits), immediate_returns=sum(flag for _, flag in revisits),
                progress_within_window=meaningful, no_progress_within_window=len(revisits) - meaningful,
                longest_no_progress=int(longest), horizon=window)


@torch.inference_mode()
def trace(policy, temperature, spec, seed, ticks):
    wad, _, level = spec.partition("#")
    visual = getattr(policy, "visual", None)
    env = make_env(wad, level or "MAP01", episode_ticks=ticks, render_buffers=bool(visual))
    try:
        obs, _ = env.reset(seed=seed)
        initial = env.privileged_state()
        episode = Episode(initial, obs)
        hidden = policy.initial(1, "cpu")
        previous = torch.zeros(1, 9)
        generator = torch.Generator().manual_seed(1729)
        counts, visits, trajectory = Counter(), Counter(), []
        buttons = np.zeros(9, dtype=np.int8)
        head_mass = np.zeros(9)
        finish, last_cell = False, episode.cell(initial)
        initial_cell = last_cell
        latency, pending_use = [], []
        last_door = False
        while not finish:
            before = episode.before
            prev_use = buttons[7]
            tick = time.perf_counter()
            logits, _, hidden = policy(pack([obs], "cpu", visual), previous, hidden)
            previous = decode(choose(logits, temperature, generator))
            buttons = previous[0].numpy().astype(np.int8)
            latency.append((time.perf_counter() - tick) * 1000)
            probabilities = [(head / max(temperature, 1e-5)).softmax(-1)[0].numpy() for head in logits]
            head_mass += np.concatenate([head[1:] for head in probabilities])
            entities = obs["visible_entities"]
            enemies = entities["mask"].astype(bool) & np.isin(entities["entity_type"], (1, 2, 3))
            centered = bool(np.any(enemies & (np.abs(entities["features"][:, 1]) < .17)))
            rays = obs["rays"]
            facing = np.r_[0:5, 60:64]
            door = bool(np.any(np.isin(rays["hit_type"][facing], (2, 3))
                               & (rays["distance"][facing] * RAY_RANGE < 72)))
            edge = bool(buttons[7] and not prev_use)
            index = len(trajectory)
            if edge and door:
                pending_use.append(index)
            pending_use = [attempt for attempt in pending_use if index - attempt <= 24]
            counts.update(button for button, down in zip(BUTTONS, buttons) if down)
            counts.update({k: int(v) for k, v in dict(
                use_edges=edge, near_door=door, near_door_use=edge and door,
                door_approaches=door and not last_door,
                use_without_door=edge and not door, enemy_visible=bool(enemies.any()),
                enemy_centered=centered, attack_with_enemy=buttons[6] and enemies.any(),
                attack_centered=buttons[6] and centered,
                attack_no_enemy=buttons[6] and not enemies.any(),
                combat_move=buttons[:4].any() and enemies.any(),
                turn_without_move=buttons[4:6].any() and not buttons[:4].any(),
            ).items()})
            last_door = door
            obs, _, term, trunc, _ = env.step(buttons)
            state = env.privileged_state()
            cell = episode.cell(state)
            counts["revisited_entries"] += int(cell != last_cell and cell in episode.cells)
            counts["cell_entries"] += int(cell != last_cell)
            visits[cell] += 1
            last_cell = cell
            ammo = float(np.maximum(episode.vitals[4:8] - obs["vitals"][4:8], 0).sum())
            counts["ammo_spent_observed"] += int(ammo)
            counts["ammo_spent_without_enemy"] += int(ammo) * int(not enemies.any())
            doors_before = len(episode.doors)
            episode.step(state, obs, buttons, RewardConfig(), 0)
            opened = len(episode.doors) - doors_before
            if opened and pending_use:
                counts["door_use_successes"] += 1
                pending_use.clear()
            trajectory.append([
                state["tic"], round(state["x"], 1), round(state["y"], 1),
                round(state["angle"], 1), "".join(map(str, buttons)), int(door),
                int(enemies.any()), state["kills"] - before["kills"], int(ammo),
                opened, int(state["damage_taken"] - before["damage_taken"]),
                int((state["keys"] > before["keys"]).any() or state["exit_reached"]), *cell,
            ])
            finish = term or trunc
        return dict(
            map=env.map_name, wad=Path(wad).name, seed=seed, **episode.metrics(),
            decisions=len(trajectory), counters=dict(counts),
            mean_button_probability=dict(zip(BUTTONS, (head_mass / len(trajectory)).tolist())),
            most_visited=[(list(cell), count) for cell, count in visits.most_common(5)],
            geometry=geometry_summary(env, trajectory),
            revisit=revisit_context(trajectory, initial_cell),
            mean_ms=float(np.mean(latency)), p95_ms=float(np.percentile(latency, 95)),
            max_ms=max(latency), initial_cell=initial_cell,
            trajectory=trajectory,
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--map", action="append", help="WAD#MAP or just MAPnn for Freedoom")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--ticks", type=int, default=2100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    policy = load_policy(state)
    temperature = state.get("temperature", 0.0)
    start = time.perf_counter()
    rows = []
    for spec in args.map or ("MAP01", "MAP02"):
        if len(spec) == 5 and spec.startswith("MAP") and spec[3:].isdigit():
            spec = f"{IWAD}#{spec}"
        for seed in args.seed or (41, 97):
            rows.append(trace(policy, temperature, spec, seed, args.ticks))
    fields = ("exit", "survival", "keys", "doors", "unlocks", "kills", "coverage", "damage", "proxy")
    summary = {field: float(np.mean([row[field] for row in rows])) for field in fields}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        summary=summary, seconds=time.perf_counter() - start, ticks=args.ticks,
        trajectory_columns=["tic", "x", "y", "angle", "buttons", "near_door", "enemy_visible",
                            "kills_delta", "ammo_spent", "doors_delta", "damage_delta", "key_or_exit",
                            "cell_x", "cell_y"],
        episodes=rows,
    ), separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
