"""Small, seeded UDMF curriculum maps built from connected rooms."""
from pathlib import Path
import json
import random
import struct

ROOT = Path(__file__).resolve().parents[1]


def write_map(path, tier, seed, plan=None):
    rng = random.Random(seed)
    width = rng.choice((112, 128, 144, 160))
    length = rng.choice((2, 3)) if tier < 3 else rng.choice((4, 5, 6))
    rooms = [(i, 0) for i in range(length)]
    if tier >= 3:
        rooms += [(1, -1), (1, 1), (2, 1)]
    door = (2, 0) if tier >= 3 else None
    height = width
    exit_room = (length - 1, 0)
    spawn = (0, 0)
    switch = None
    locked = tier >= 4
    if plan:
        rooms, door, exit_room, spawn, switch, locked, width, height = (
            plan[k] for k in ("rooms", "door", "exit", "spawn", "switch", "locked", "width", "height")
        )
    mirror = rng.choice((-1, 1))
    rotate = rng.randrange(4)

    def transform(x, y):
        y *= mirror
        for _ in range(rotate):
            x, y = -y, x
        return x, y

    blocks = ['namespace = "zdoom";']
    vertices, sides = {}, 0

    def emit(kind, **args):
        fields = " ".join(f"{k} = {v};" for k, v in args.items())
        blocks.append(f"{kind} {{ {fields} }}")

    def vertex(point):
        if point not in vertices:
            vertices[point] = len(vertices)
            emit("vertex", x=f"{point[0]}.0", y=f"{point[1]}.0")
        return vertices[point]

    def side(sector, middle):
        nonlocal sides
        wall = plan.get("wall", "STARTAN3") if plan else "STARTAN3"
        door_texture = plan.get("door_texture", "BIGDOOR2") if plan else "BIGDOOR2"
        emit("sidedef", sector=sector, texturetop=f'"{door_texture}"', texturebottom=f'"{wall}"',
             texturemiddle=middle)
        sides += 1
        return sides - 1

    for room in rooms:
        emit("sector", heightfloor=0, heightceiling=0 if room == door else 128,
             texturefloor='"FLOOR0_1"', textureceiling='"CEIL1_1"',
             lightlevel=plan.get("light", 192) if plan else 192,
             **({"id": 7} if room == door and switch else {}))
    for i, (x, y) in enumerate(rooms):
        corners = [(x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y)]
        neighbors = [(x - 1, y), (x, y + 1), (x + 1, y), (x, y - 1)]
        for j, neighbor in enumerate(neighbors):
            other = rooms.index(neighbor) if neighbor in rooms else None
            # On a door line the front side must face the player and the back the door.
            if other is not None and (rooms[i] == door or (i > other and neighbor != door)):
                continue
            a, b = corners[j], corners[(j + 1) % 4]
            a, b = (transform(p[0] * width, p[1] * height) for p in (a, b))
            if mirror < 0:
                a, b = b, a
            is_exit = (x, y) == exit_room and j == 2
            is_switch = switch == ((x, y), j)
            if other is None:
                material = plan.get("wall", "STARTAN3") if plan else "STARTAN3"
                if plan and (is_exit or is_switch):
                    material = plan.get("switch_texture", "SW1BRCOM")
                texture = f'"{material}"'
            else:
                texture = '"-"'
            line = dict(v1=vertex(a), v2=vertex(b), sidefront=side(i, texture))
            if other is None:
                line.update(blocking="true")
                if is_exit:
                    line.update(special=243, playeruse="true")
                elif is_switch:
                    line.update(special=11, arg0=7, arg1=16, playeruse="true")
            else:
                line.update(sideback=side(other, '"-"'), twosided="true")
                if neighbor == door and not switch:
                    line.update(special=13 if locked else 12, arg1=16, arg2=105,
                                arg3=2 if locked else 0, playeruse="true", repeatspecial="true")
            emit("linedef", **line)

    def thing(room, kind, angle=0, dx=0, dy=0):
        x, y = transform((room[0] + .5) * width + dx, (room[1] + .5) * height + dy)
        emit("thing", x=f"{x:.1f}", y=f"{y:.1f}", type=kind,
             angle=(angle * mirror + 90 * rotate) % 360, skill1="true", skill2="true",
             skill3="true", skill4="true", skill5="true", single="true")

    if plan:
        thing(spawn, 1, plan["heading"], dy=rng.choice((-16, 0, 16)))
        for placement in plan["things"]:
            thing(*placement)
        key_room = plan["key"]
    else:
        thing((0, 0), 1, rng.choice((0, 0, 45, 90, 270)), dy=rng.choice((-16, 0, 16)))
        if tier >= 2:
            thing((1, 0) if tier == 2 else (3, 0), rng.choice((3001, 3004, 9)), 180)
            thing((1, 0), 2007, dy=-32)
        if tier >= 3:
            thing((1, 1), 2011, dy=20)
        key_room = rng.choice(((1, -1), (2, 1))) if tier >= 4 else None
        if key_room is not None:
            thing(key_room, 5)
        if tier >= 5:
            thing((length - 1, 0), 3001, 180)

    lumps = [(b"MAP01", b""), (b"TEXTMAP", "\n".join(blocks).encode()), (b"ENDMAP", b"")]
    body, directory = bytearray(), bytearray()
    for name, data in lumps:
        directory += struct.pack("<ii8s", 12 + len(body), len(data), name)
        body += data
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sii", b"PWAD", len(lumps), 12 + len(body)) + body + directory)
    if plan:
        plan["frame"] = (mirror, rotate)
        return path
    goals = {"exit": transform(length * width - 32, width / 2)}
    if door is not None:
        goals["door"] = transform(door[0] * width - 32, width / 2)
    if key_room is not None:
        goals["key"] = transform((key_room[0] + .5) * width, (key_room[1] + .5) * width)
    path.with_suffix(".json").write_text(json.dumps(goals), encoding="utf-8")
    return path


def scenarios(split, directory=ROOT / "runs" / "maps"):
    seed_base, count = {"train": (100, 4), "holdout": (900, 2), "test": (700, 2)}[split]
    for tier in range(1, 6):
        for index in range(count):
            seed = seed_base + tier * 1000 + index
            yield tier, write_map(directory / f"{split}-{tier}-{seed}.wad", tier, seed)
