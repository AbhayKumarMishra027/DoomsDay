"""Varied training maps and structurally disjoint evaluation families."""
from collections import deque
from pathlib import Path
import random

from doom_env.wrapper import IWAD

from training.maps import write_map

DIRECTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))
FAMILIES = {
    "train": (
        ("####", ".#.#", "####", "#..."),
        ("###.", "#.##", "###.", "..##"),
        ("#####", "#...#", "#####", "..#.."),
        ("##..#", ".####", "###.#", "..###"),
    ),
    "dev": (
        ("###..", "..###", "###.#", "#.###"),
        ("..###", "###.#", "#.###", "###.."),
    ),
    "test": (
        ("####.", "#..##", "#.#.#", "#####", "..#.."),
        ("#.#..", "#####", "#.#.#", "#####", "#...#"),
    ),
}


def neighbors(room):
    x, y = room
    return [(x + dx, y + dy) for dx, dy in DIRECTIONS]


def reachable(start, rooms):
    seen, queue = {start}, deque([start])
    while queue:
        for neighbor in neighbors(queue.popleft()):
            if neighbor in rooms and neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def layout(split, tier, seed, index, shape=None):
    rng = random.Random(seed)
    custom = shape is not None
    shape = shape or FAMILIES[split][index % len(FAMILIES[split])]
    rooms = {(x, y) for y, row in enumerate(shape) for x, char in enumerate(row) if char == "#"}
    if tier == 2 and split == "train" and not custom:
        rooms = {(0, 0), (1, 0), (0, 1), (1, 1)}
    spawn = rng.choice(sorted(r for r in rooms if r[0] <= min(x for x, _ in rooms) + 1))
    east = max(x for x, _ in rooms)
    attach = rng.choice(sorted(r for r in rooms if r[0] == east and r != spawn))
    gate = (east + 1, attach[1])
    exit_room = (east + 2, attach[1])
    locked = tier == 4 or (tier == 5 and index % 2 == 0)
    switch = None
    door = gate if tier >= 3 else None
    key = None
    if locked:
        available = sorted(rooms - {spawn, attach})
        if custom:
            ends = [room for room in available if sum(n in rooms for n in neighbors(room)) == 1]
            if not ends:
                raise ValueError("Exploration key requires a detour into a dead end")
            available = ends
        key = rng.choice(available)
    elif tier == 5:
        locations = [(room, side) for room in sorted(rooms - {spawn, attach})
                     for side, neighbor in enumerate(neighbors(room))
                     if neighbor not in rooms and neighbor != gate]
        switch = rng.choice(locations)
    things = []
    available = sorted(rooms - {spawn, key})
    if tier >= 2:
        for room in rng.sample(available, min(len(available), 1 if tier < 5 else 3)):
            things.append((room, rng.choice((3001, 3004, 9)), rng.randrange(4) * 90,
                           rng.choice((-16, 16)), rng.choice((-16, 16))))
        things.extend([(spawn, 2001, 0, -25, 20), (spawn, 2008, 0, 25, -20)])
    if tier >= 3:
        things.append((rng.choice(available), 2011, 0, -24, -24))
    if key:
        things.append((key, 5, 0, 0, 0))
    rooms.update((gate, exit_room))
    if reachable(spawn, rooms) != rooms:
        raise ValueError("Disconnected map")
    if door:
        before = reachable(spawn, rooms - {door})
        if exit_room in before or (key and key not in before) or (switch and switch[0] not in before):
            raise ValueError("Invalid gate dependency")
    return dict(rooms=sorted(rooms), spawn=spawn, door=door, exit=exit_room, switch=switch, key=key,
                locked=locked, width=rng.choice((112, 144, 192, 224)),
                height=rng.choice((112, 160, 208)), heading=rng.randrange(8) * 45, things=things)


def scenarios(split, directory):
    seed_base, count = {"train": (10000, 4), "dev": (20000, 2), "test": (30000, 2)}[split]
    for tier in range(1, 6):
        for index in range(count):
            seed = seed_base + 100 * tier + index
            plan = layout(split, tier, seed, index)
            yield tier, write_map(directory / f"diverse-{split}-{tier}-{index}.wad", tier, seed, plan)


def curriculum(directory):
    stages = {tier: [] for tier in range(1, 6)}
    for tier, path in scenarios("train", directory):
        stages[tier].append(path)
    # Public IWAD training levels are disjoint from MAP01-04 used for evaluation.
    for tier, name in ((3, "MAP05"), (4, "MAP06"), (5, "MAP05"), (5, "MAP06")):
        stages[tier].append((Path(IWAD), name))
    return stages
