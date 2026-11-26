"""Public, seeded micro-benchmarks and disjoint training-only demonstration maps."""
from pathlib import Path
import random

from doom_env.wrapper import IWAD

from training.maps import write_map

TASKS = ("escape", "corridor", "rooms", "door", "key", "switch", "combat")
SPLIT_SEEDS = {"train": 61000, "dev": 73000, "test": 89000}


def plan_for(task, seed):
    rng = random.Random(seed)
    end, spawn, door, key, trigger = (2, 0), (0, 0), None, None, None
    rooms = {(0, 0), (1, 0), (2, 0)}
    width, height = rng.choice((96, 120, 144, 168)), rng.choice((96, 128, 160))
    heading = rng.choice((-90, -45, 0, 0, 45, 90))
    things = []
    if task == "escape":
        heading = rng.choice((135, 180, 225))
        rooms.update(((0, 1), (1, -1)))
    if task == "corridor":
        height = rng.choice((72, 80, 96))
        rooms.add((3, 0))
        end = (3, 0)
    if task == "rooms":
        end = (2, rng.choice((-1, 1)))
        side = end[1]
        rooms = {(0, 0), (1, 0), (2, 0), (0, side), (1, side), end, (1, -side)}
    if task in ("door", "key", "switch"):
        door, end = (1, 0), (2, 0)
    if task in ("key", "switch"):
        side = rng.choice((-1, 1))
        alcove = (0, side)
        rooms.update((alcove, (0, -side)))
        if task == "key":
            key = alcove
            things.append((key, 5))
        else:
            trigger = (alcove, 0)
    if task == "combat":
        things.append(((1, 0), rng.choice((3001, 3004)), 180, 0, rng.choice((-14, 0, 14))))
        if seed % 3 == 0:
            things.append(((2, 0), 3001, 180))
        heading = rng.choice((-45, 0, 45))
    return dict(rooms=sorted(rooms), spawn=spawn, door=door, exit=end, switch=trigger,
                locked=key is not None, key=key, width=width, height=height, heading=heading,
                things=things, light=rng.choice((144, 176, 208, 224)),
                wall=rng.choice(("STARTAN3", "BROWN1", "STONE2")),
                door_texture=rng.choice(("BIGDOOR2", "BIGDOOR3")),
                switch_texture=rng.choice(("SW1BRCOM", "SW1COMP", "SW1START")))


def scenarios(split, directory, count, offset=0):
    for index, task in enumerate(TASKS):
        for repetition in range(offset, offset + count):
            seed = SPLIT_SEEDS[split] + 1000 * index + repetition
            plan = plan_for(task, seed)
            tier = 1 if task == "combat" else 4 if task == "key" else 3 if task in ("door", "switch") else 2
            path = write_map(directory / f"skill-{split}-{task}-{repetition:02}.wad", tier, seed, plan)
            yield task, tier, seed, path, plan


def curriculum(directory):
    stages = {tier: [] for tier in range(1, 6)}
    skilled = list(scenarios("train", directory, 4, offset=32))
    for task, tier, _, path, _ in skilled:
        stages[tier].append(path)
        if task in ("door", "key", "switch", "combat"):
            stages[5].append(path)
    stages[5].extend((Path(IWAD), level) for level in ("MAP05", "MAP06"))
    return stages
