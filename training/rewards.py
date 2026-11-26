"""Training-only reward and episode metrics from the organizer's wrapper."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    exit: float = 12.0
    key: float = 2.0
    door: float = 0.6
    unlock: float = 1.8
    kill: float = 0.65
    item: float = 0.12
    damage: float = -0.015
    death: float = -2.0
    time: float = -0.012
    stuck: float = -0.035
    ammo: float = -0.008
    novelty: float = 0.24
    novelty_cap: int = 50
    progress: float = 0.7
    revisit: float = 0.0
    blind_attack: float = 0.0
    weapon_switch: float = 0.0


class Episode:
    def __init__(self, initial, observation, goals=None):
        self.before = initial
        self.vitals = observation["vitals"]
        self.entities = observation["visible_entities"]
        self.cells = {self.cell(initial)}
        self.doors = set()
        self.goals = goals
        # A closed door has no clearance. Use the initial heights to avoid rewarding
        # moving platforms or counting the same door every time it closes and opens.
        self.closed = ((initial["sector_ceiling"] - initial["sector_floor"] <= 1)
                       & (initial["door_lock"] >= 0))
        self.stuck_steps = self.move_steps = 0
        self.totals = {}

    @staticmethod
    def cell(state):
        return int(state["x"] // 64), int(state["y"] // 64)

    def step(self, state, observation, buttons, config, novelty_scale):
        cell = self.cell(state)
        revisit = cell != self.cell(self.before) and cell in self.cells
        novel = cell not in self.cells and len(self.cells) <= config.novelty_cap
        self.cells.add(cell)
        moved = np.hypot(state["x"] - self.before["x"], state["y"] - self.before["y"])
        trying = bool(buttons[:4].any())
        stuck = trying and moved < 1.0 and not state["finished"]
        self.stuck_steps += stuck
        self.move_steps += trying
        clearance = state["sector_ceiling"] - state["sector_floor"]
        locks = state["door_lock"]
        progress = 0.0
        if self.goals and not state["dead"]:
            if "key" in self.goals and not self.before["keys"].any():
                target = self.goals["key"]
            elif "door" in self.goals and not self.doors:
                target = self.goals["door"]
            else:
                target = self.goals["exit"]
            distance_before = np.hypot(self.before["x"] - target[0], self.before["y"] - target[1])
            distance_after = np.hypot(state["x"] - target[0], state["y"] - target[1])
            progress = config.progress * (distance_before - distance_after) / 128
        openings = set(np.flatnonzero(self.closed & (clearance >= 56))) - self.doors
        self.doors.update(openings)
        door = sum(locks[i] == 0 for i in openings)
        unlock = sum(locks[i] != 0 for i in openings)
        vitals = observation["vitals"]
        ammo = float(np.maximum(self.vitals[4:8] - vitals[4:8], 0).sum())
        enemy = self.entities["mask"].astype(bool) & np.isin(self.entities["entity_type"], (1, 2, 3))
        terms = dict(
            exit=config.exit * state["exit_reached"], death=config.death * state["dead"],
            key=config.key * float((state["keys"] > self.before["keys"]).sum()),
            kill=config.kill * (state["kills"] - self.before["kills"]),
            item=config.item * (state["items"] - self.before["items"]),
            damage=config.damage * (state["damage_taken"] - self.before["damage_taken"]),
            door=config.door * door, unlock=config.unlock * unlock, time=config.time,
            stuck=config.stuck * stuck, ammo=config.ammo * ammo,
            novelty=config.novelty * novelty_scale * novel,
            progress=progress,
            revisit=config.revisit * revisit,
            blind_attack=config.blind_attack * bool(buttons[6] and not enemy.any()),
            weapon_switch=config.weapon_switch * bool(buttons[8]),
        )
        for name, value in terms.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(value)
        self.before, self.vitals = state, vitals
        self.entities = observation["visible_entities"]
        return float(sum(terms.values()))

    def metrics(self):
        state = self.before
        keys = int(state["keys"].sum())
        locked = sum(state["door_lock"][i] != 0 for i in self.doors)
        return dict(
            exit=int(state["exit_reached"]), survival=int(not state["dead"]),
            keys=keys, doors=len(self.doors), unlocks=int(locked), kills=state["kills"],
            damage=state["damage_taken"], coverage=len(self.cells), health=state["health"],
            ticks=state["tic"], reward=sum(self.totals.values()),
            stuck=self.stuck_steps / max(1, self.move_steps),
            proxy=float(100 * state["exit_reached"] + 10 * keys + 4 * len(self.doors)
                        + 8 * locked + min(60, len(self.cells)) * 0.4 + 3 * state["kills"]
                        - 0.06 * state["damage_taken"] - 10 * state["dead"]
                        + state["exit_reached"] * (0.02 * state["health"]
                                                 - 0.002 * state["tic"])),
        )
