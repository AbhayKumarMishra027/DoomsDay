"""Disjoint randomized combat/progression curriculum and evaluation cohorts."""
from pathlib import Path
import random

from doom_env.wrapper import IWAD
from training.maps import write_map

BASE_SEED = {"dagger": 151000, "combat": 171000, "dev": 251000, "test": 351000}
PUBLIC = {"dagger": ("MAP05","MAP06","MAP11","MAP12"), "combat": ("MAP05","MAP06","MAP11","MAP12"),
          "dev": ("MAP15","MAP16"), "test": ("MAP17","MAP18","MAP19","MAP20")}


def plan_for(seed, mode, split):
    rng = random.Random(seed)
    width, height = rng.choice((108,128,148,180)), rng.choice((96,112,144))
    side = rng.choice((-1,1))
    end, spawn = (3,0), (0,0)
    main = {(i,0) for i in range(4)}
    if mode == 0:
        height = rng.choice((76,88,100))
        rooms = main | {(0,side),(2,-side)}
    elif mode == 1:
        # A solid island between two passages, with ambushes at its corners.
        main.remove((1,0))
        rooms = main | {(i,y) for i in range(3) for y in (-1,1)}
    else:
        rooms = main | {(0,side),(1,side),(1,-side),(2,-side)}
    if split == "test":
        rooms |= {(-1,0),(-1,-side)}
    door = (2,0) if mode >= 2 else None
    key = (0,side) if mode == 3 else None
    switch = ((1,side),1 if side > 0 else 3) if mode == 4 else None
    available = sorted(rooms - {spawn, door, key})
    enemy_rooms = rng.sample(available, k=min(len(available), rng.randint(2,4)))
    if mode == 0 and (1,0) not in enemy_rooms:
        enemy_rooms[0] = (1,0)
    things = [(room,rng.choice((3001,3002,3004,9)),rng.randrange(4)*90,
               rng.choice((-14,8)),rng.choice((-12,12))) for room in enemy_rooms]
    things.append(((0,side),2012,0,12,-14))
    if mode != 0:
        things += [((0,side),2007,0,-15,16), ((1,side) if (1,side) in rooms else (0,-side),
                                             2011,0,8,9)]
    if key:
        things.append((key,5,0,-15,15))
    return dict(rooms=sorted(rooms),spawn=spawn,door=door,key=key,exit=end,switch=switch,locked=bool(key),
                width=width,height=height,heading=rng.choice((-90,-45,0,45,90,180)),things=things,
                light=rng.choice((144,176,208,224)),wall=rng.choice(("STARTAN3","BROWN1","STONE2")),
                door_texture=rng.choice(("BIGDOOR2","BIGDOOR3")),
                switch_texture=rng.choice(("SW1BRCOM","SW1COMP","SW1START")))


def scenarios(split, directory, count, round_index=0):
    for index in range(count):
        mode = index % (2 if split == "combat" else 5)
        seed = BASE_SEED[split] + 100 * round_index + index
        plan = plan_for(seed, mode, split)
        task = ("corridor-combat","island-ambush","combat-door","combat-key","combat-switch")[mode]
        path = write_map(directory / f"v2-{split}-{seed}-{task}.wad", mode+1, seed, plan)
        yield task, min(mode+1,4), seed, path, "MAP01", plan
    for i, name in enumerate(PUBLIC[split]):
        yield "public", 4, BASE_SEED[split]+100*round_index+50+i, Path(IWAD), name, None
