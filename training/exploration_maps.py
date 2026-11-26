"""Training-only exploration tasks, ordered from forks to return trips with keys."""
from pathlib import Path

from doom_env.wrapper import IWAD

from training.diverse import layout
from training.maps import write_map

SHAPES = (
    ("..#.", "####", ".#.."),
    (".#..", "####", "..#.", "..#."),
    ("####", "#..#", "####", "..#."),
    ("..#.", "####", "#.#.", "###."),
    ("..#..", "#####", ".#.#.", "##.##"),
    ("#...#", "#####", "#...#", "###.#"),
)
STAGES = ((0, 1), (2, 3), (0, 3), (4, 5), (4, 5, 2, 3))
SEED_BASE = 40000


def plans():
    for tier, variants in enumerate(STAGES, 1):
        for index in range(4):
            seed = SEED_BASE + 100 * tier + index
            shape = SHAPES[variants[index % len(variants)]]
            plan = layout("train", tier, seed, index, shape=shape)
            plan["width"] = min(plan["width"], 160)
            plan["height"] = min(plan["height"], 160)
            if tier < 5:
                plan["things"] = [thing for thing in plan["things"] if thing[1] == 5]
            yield tier, index, seed, plan


def curriculum(directory):
    stages = {tier: [] for tier in range(1, 6)}
    for tier, index, seed, plan in plans():
        path = directory / f"explore-{tier}-{index}.wad"
        stages[tier].append(write_map(path, tier, seed, plan))
    stages[5].extend((Path(IWAD), name) for name in ("MAP05", "MAP06"))
    return stages
