"""Generate training-only recovery/combat labels on a fixed public training split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

from doom_env import make_env
from doom_env.wrapper import IWAD
import numpy as np

from training.imitation import encode_demos
from training.rewards import Episode, RewardConfig

LEVELS = ("MAP05", "MAP06", "MAP11", "MAP12")
ANGLES = np.arange(64) * (2 * np.pi / 64)


def demonstration(spec):
    level, seed = spec
    rng = np.random.default_rng(seed)
    env = make_env(IWAD, level, episode_ticks=2400, render_buffers=True)
    frames, buttons, phases = [], [], []
    try:
        obs, _ = env.reset(seed=seed)
        state = env.privileged_state()
        episode = Episode(state, obs)
        yaw_goal = state["angle"]
        visit_count = {}
        previous = np.zeros(9, dtype=np.int8)
        last_use = -100
        for tick in range(600):
            rays = obs["rays"]
            distance, hits = rays["distance"] * 1024, rays["hit_type"]
            angle = state["angle"]
            cell = Episode.cell(state)
            visit_count[cell] = visit_count.get(cell, 0) + 1
            can_use = (hits[0] == 2 or (hits[0] == 3 and state["keys"].any())) and distance[0] < 62
            if tick % 8 == 0 or distance[0] < 24:
                angles = ANGLES + np.radians(angle)
                lengths = np.minimum(distance, 130)
                x = np.floor((state["x"] + np.cos(angles) * lengths) / 64).astype(int)
                y = np.floor((state["y"] + np.sin(angles) * lengths) / 64).astype(int)
                familiar = np.array([visit_count.get(point, 0) for point in zip(x, y)])
                doors = (hits == 2) | ((hits == 3) & state["keys"].any())
                best = np.argmax(.012 * lengths - .35 * np.log1p(familiar) + .26 * np.cos(ANGLES)
                                 + .65 * doors - (distance < 26) * 3 + rng.uniform(0, .18, 64))
                yaw_goal = angle + np.degrees(ANGLES[best])
            yaw_error = (yaw_goal - angle + 180) % 360 - 180
            action = np.zeros(9, dtype=np.int8)
            phase = 0
            entities = obs["visible_entities"]
            types = entities["entity_type"]
            readable = entities["mask"].astype(bool)
            threats = np.flatnonzero(readable & np.isin(types, (1, 2, 3)))
            items = np.flatnonzero(readable & ((types == 9) | ((types == 5) & (state["health"] < 70))))
            if len(threats) and entities["features"][threats[0], 0] < .55 and obs["vitals"][3] > 0:
                phase = 3
                bearing = entities["features"][threats[0], 1]
                if abs(bearing) > .15:
                    action[4 if bearing > 0 else 5] = 1
                else:
                    action[6] = 1
                    side = 2 if distance[16] > distance[48] else 3
                    if distance[16 if side == 2 else 48] > 45:
                        action[side] = 1
                    elif distance[0] > 90:
                        action[0] = 1
            elif can_use and tick - last_use > 20 and not previous[7]:
                last_use = tick
                phase = 1
                action[7] = 1
            elif can_use and tick - last_use < 10:
                phase = 1
            else:
                if len(items) and entities["features"][items[0], 0] < .16:
                    yaw_error = float(np.degrees(np.arcsin(
                        np.clip(entities["features"][items[0], 1], -1, 1))))
                if abs(yaw_error) > 15:
                    action[4 if yaw_error > 0 else 5] = 1
                if abs(yaw_error) < 24 and (distance[0] > 25 or hits[0] == 5):
                    action[0] = 1
            frames.append(obs)
            buttons.append(action)
            phases.append(phase)
            obs, _, terminated, truncated, _ = env.step(action)
            state = env.privileged_state()
            episode.step(state, obs, action, RewardConfig(), 0)
            previous = action
            if terminated or truncated:
                break
        return encode_demos(frames, buttons, phases), dict(level=level, seed=seed, decisions=len(frames),
                                                            **episode.metrics())
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(demonstration, [(level, seed) for level in LEVELS for seed in (707, 797, 877)]))
    rows = [row for _, row in outcomes]
    # Keep partial demonstrations with actual combat or progression.
    useful = [batch for batch, row in outcomes if row["kills"] or row["keys"] or row["doors"] or row["exit"]]
    if not useful:
        raise RuntimeError("No public demonstration achieved an event")
    arrays = [np.concatenate(columns) for columns in zip(*useful)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, *arrays)
    summary = dict(episodes=rows, retained=len(useful), decisions=len(arrays[0]),
                   seconds=time.perf_counter() - start)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "episodes"})


if __name__ == "__main__":
    main()
