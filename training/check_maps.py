"""Verify generated layouts in ViZDoom, including a combat-free mechanical exit probe."""
import argparse
from collections import deque
import math
from pathlib import Path

from doom_env import make_env
import numpy as np

from training.diverse import DIRECTIONS, layout, neighbors
from training.maps import write_map


def route(start, goal, rooms):
    queue = deque([start])
    parents = {start: None}
    while queue and goal not in parents:
        here = queue.popleft()
        for room in neighbors(here):
            if room in rooms and room not in parents:
                parents[room] = here
                queue.append(room)
    result = []
    while goal != start:
        result.append(goal)
        goal = parents[goal]
    return reversed(result)


def mechanical_exit(path, plan, record=None, combat=False, seed=41):
    env = make_env(path, episode_ticks=4200, render_buffers=record is not None)
    obs, _ = env.reset(seed=seed)
    state = env.privileged_state()
    width, height = plan["width"], plan["height"]
    mirror, rotation = plan["frame"]

    def world(x, y):
        y *= mirror
        for _ in range(rotation):
            x, y = -y, x
        return x, y

    def center(room):
        return world((room[0] + .5) * width, (room[1] + .5) * height)

    def step(button=None, phase=0):
        nonlocal state, obs
        action = np.zeros(9, dtype=np.int8)
        if button is not None:
            action[button] = 1
        if record is not None:
            record(obs, action, phase)
        obs, _, _, _, _ = env.step(action)
        state = env.privileged_state()
        if state["dead"] or state["timeout"]:
            raise RuntimeError("Teacher did not survive or exceeded the tic budget")

    def fight():
        if not combat:
            return False
        entities = obs["visible_entities"]
        enemies = np.flatnonzero(entities["mask"] & np.isin(entities["entity_type"], (1, 2, 3)))
        if not len(enemies):
            return False
        distance, bearing = entities["features"][enemies[0], :2]
        if distance > .7 or obs["vitals"][3] <= 0:
            return False
        button = (4 if bearing > 0 else 5) if abs(bearing) > .18 else 6
        step(button, phase=3)
        return True

    def steer(target, arrive=True, radius=19):
        for _ in range(240 if combat else 110):
            if fight():
                continue
            x, y = target[0] - state["x"], target[1] - state["y"]
            distance = math.hypot(x, y)
            error = (math.degrees(math.atan2(y, x)) - state["angle"] + 180) % 360 - 180
            if arrive and distance < radius:
                return
            if not arrive and abs(error) < 18:
                return
            step((4 if error > 0 else 5) if abs(error) >= 18 else 0)
        raise RuntimeError(f"Could not reach {target} from {state['x'], state['y']}")

    def use_wall(room, side, wait=0):
        dx, dy = DIRECTIONS[side]
        x, y = (room[0] + .5) * width, (room[1] + .5) * height
        distance = (width if dx else height) / 2
        wall = world(x + dx * distance, y + dy * distance)
        for offset in (34, 24):
            approach = world(x + dx * (distance - offset), y + dy * (distance - offset))
            steer(approach, radius=12)
            for _ in range(3):
                step()
            steer(wall, arrive=False)
            step(7, phase=1 if wait else 2)
            if state["exit_reached"]:
                return
            for _ in range(wait):
                step(phase=1)
            if wait:
                door_idx = plan["rooms"].index(plan["door"])
                if state["sector_ceiling"][door_idx] - state["sector_floor"][door_idx] >= 56:
                    return
        raise RuntimeError(f"Trigger failed at room {room}, side {side}, position {(state['x'], state['y'])}")

    try:
        room = plan["spawn"]
        all_rooms = set(plan["rooms"])
        door, goal = plan["door"], plan["exit"]
        before_door = all_rooms - {door}

        def visit(dest, allowed):
            nonlocal room
            for cell in route(room, dest, allowed):
                steer(center(cell), radius=16 if cell == plan["key"] else 19)
            room = dest

        if plan["key"] is not None:
            visit(plan["key"], before_door)
            assert state["keys"].any(), "Could not pick up the key"
        if plan["switch"]:
            switch_room, side = plan["switch"]
            visit(switch_room, before_door)
            use_wall(switch_room, side, wait=20)
        if door and not plan["switch"]:
            previous = (door[0] - 1, door[1])
            visit(previous, before_door)
            use_wall(previous, 2, wait=16)
        visit(goal, all_rooms)
        use_wall(goal, 2)
        assert state["exit_reached"], "Could not activate the exit"
        return state
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/map-check"))
    parser.add_argument("--only", action="append")
    parser.add_argument("--exploration", action="store_true", help="Check the visit-memory training curriculum")
    args = parser.parse_args()
    if args.exploration:
        from training.exploration_maps import plans

        checks = [(f"explore-{tier}-{index}", tier, seed, plan) for tier, index, seed, plan in plans()]
    else:
        checks = []
        for split, base, count in (("train", 10000, 4), ("dev", 20000, 2), ("test", 30000, 2)):
            for tier in range(1, 6):
                for index in range(count):
                    seed = base + 100 * tier + index
                    checks.append((f"{split}-{tier}-{index}", tier, seed, layout(split, tier, seed, index)))
    passed, failures = 0, []
    for name, tier, seed, plan in checks:
        if args.only and name not in args.only:
            continue
        path = write_map(args.directory / f"{name}.wad", tier, seed, plan)
        try:
            original = make_env(path, render_buffers=False)
            try:
                obs, _ = original.reset(seed=41)
                assert original.observation_space.contains(obs)
                if plan["door"]:
                    assert original.mapinfo.door_sectors
            finally:
                original.close()
            plan["things"] = [thing for thing in plan["things"] if thing[1] not in (3001, 3004, 9)]
            clear = write_map(args.directory / f"{name}-mechanics.wad", tier, seed, plan)
            mechanical_exit(clear, plan)
            passed += 1
        except Exception as exc:
            failures.append((name, str(exc)))
    print(f"{passed}/{passed + len(failures)} layouts passed engine reset and mechanical exit")
    for failure in failures:
        print(*failure)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
