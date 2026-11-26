"""Replay fixed evaluation actions for diagnostic telemetry without querying any policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path

from doom_env import make_env
from doom_env.wrapper import GV, IWAD
import numpy as np


def audit(item):
    metadata, actions = item
    env = make_env(IWAD, metadata["map"], episode_ticks=4200, render_buffers=False)
    samples = []
    try:
        obs, _ = env.reset(seed=metadata["seed"])
        game = env._game
        counters = (GV.HITCOUNT, GV.DAMAGECOUNT, GV.DAMAGE_TAKEN, GV.KILLCOUNT)
        prior = np.array([game.get_game_variable(gv) for gv in counters])
        for action, expected, *_ in actions:
            before = env.privileged_state()
            entities = obs["visible_entities"]
            mask, types = entities["mask"], entities["entity_type"]
            enemies = entities["features"][mask.astype(bool) & np.isin(types, (1, 2, 3))]
            projectiles = entities["features"][mask.astype(bool) & (types == 4)]
            ammo_before = obs["vitals"][4:8].copy()
            selected_ammo = float(obs["vitals"][3])
            selected_weapon = int(obs["vitals"][2])
            obs, _, term, trunc, _ = env.step(action)
            after = env.privileged_state()
            np.testing.assert_allclose([after[k] for k in ("kills", "health", "damage_taken", "x", "y")],
                                       expected, atol=1e-6, rtol=0)
            current = np.array([game.get_game_variable(gv) for gv in counters])
            hits, dealt, damage, kills = np.maximum(current-prior, 0)
            prior = current
            ammo_after = [game.get_game_variable(gv) for gv in (GV.AMMO2, GV.AMMO3, GV.AMMO5, GV.AMMO6)]
            ammo_used = float(np.maximum(ammo_before - ammo_after, 0).sum())
            displacement = math.hypot(after["x"] - before["x"], after["y"] - before["y"])
            samples.append(dict(tic=after["tic"], health=before["health"], selected_ammo=selected_ammo,
                                selected_weapon=selected_weapon,
                                ammo_left=ammo_after, attack=bool(action[6]), move=bool(any(action[:4])),
                                strafe=bool(any(action[2:4])), displacement=displacement, ammo_used=ammo_used,
                                enemy_distance=float(enemies[:, 0].min()*1024) if len(enemies) else None,
                                projectile_distance=float(projectiles[:, 0].min()*1024) if len(projectiles) else None,
                                hits=hits, damage_dealt=dealt, damage=damage, kills=kills,
                                hp_delta=after["health"]-before["health"]))
        assert term and not trunc and after["dead"]
    finally:
        env.close()
    engaged = [s for s in samples if s["enemy_distance"] is not None]
    fired = [s for s in samples if s["ammo_used"] > 0]
    attacks = [s for s in samples if s["attack"]]
    projectile = [s for s in samples if s["projectile_distance"] is not None and s["projectile_distance"] < 192]
    engagement_count = sum(s["enemy_distance"] is not None and
                           (i == 0 or samples[i-1]["enemy_distance"] is None)
                           for i,s in enumerate(samples))
    misses = [i for i,s in enumerate(samples[:-8]) if s["ammo_used"] and not s["hits"]
              and s["enemy_distance"] is not None]
    recovery = sum(any(t["hits"] or t["hp_delta"] > 0 for t in samples[i+1:i+9]) for i in misses)
    summary = dict(decisions=len(samples), attack_steps=len(attacks), firing_steps=len(fired),
                   attacks_enemy_visible=sum(s["enemy_distance"] is not None for s in attacks),
                   attack_move=sum(s["move"] for s in attacks), attack_strafe=sum(s["strafe"] for s in attacks),
                   attack_displacement_steps=sum(s["displacement"] >= 1 for s in attacks),
                   attacks_empty_selected_ammo=sum(s["selected_ammo"] <= 0 for s in attacks),
                   attacks_empty_ranged_weapon=sum(s["selected_weapon"] >= 2 and s["selected_ammo"] <= 0 for s in attacks),
                   rounds_net=sum(s["ammo_used"] for s in samples), hits=sum(s["hits"] for s in samples),
                   damage_dealt=sum(s["damage_dealt"] for s in samples), damage_taken=sum(s["damage"] for s in samples),
                   firing_steps_with_hit=sum(bool(s["hits"]) for s in fired),
                   engagement_steps=len(engaged), engagement_spans=engagement_count,
                   engagement_damage=sum(s["damage"] for s in engaged),
                   move_steps=sum(s["move"] for s in samples),
                   collision_proxy_steps=sum(s["move"] and s["displacement"] < 1 for s in samples),
                   nearby_projectile_steps=len(projectile),
                   projectile_strafe_steps=sum(s["strafe"] for s in projectile),
                   injured_projectile_steps=sum(bool(s["damage"]) for s in projectile),
                   health_pickup_proxy_steps=sum(s["hp_delta"] > 0 for s in samples),
                   low_health_steps=sum(s["health"] <= 25 for s in samples),
                   final_eight_enemy=any(s["enemy_distance"] is not None for s in samples[-8:]),
                   final_eight_projectile=any(s["projectile_distance"] is not None for s in samples[-8:]),
                   miss_followups=len(misses), recovered_followups=recovery)
    return dict(map=metadata["map"], seed=metadata["seed"], summary=summary, samples=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    meta = json.loads((args.benchmark/"results.json").read_text())["episodes"]
    with gzip.open(args.benchmark/"decision-traces.jsonl.gz", "rt", encoding="utf-8") as trace:
        rows = list(map(json.loads, trace))
    jobs = [(m, t["decisions"]) for m,t in zip(meta,rows,strict=True) if m["dead"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        episodes = list(pool.map(audit, jobs))
    assert len(episodes) == 16
    totals = {k: float(sum(e["summary"][k] for e in episodes)) for k in episodes[0]["summary"]}
    engaged = [s["enemy_distance"] for e in episodes for s in e["samples"] if s["enemy_distance"] is not None]
    firing = [s["enemy_distance"] for e in episodes for s in e["samples"]
              if s["ammo_used"] and s["enemy_distance"] is not None]
    totals.update(median_visible_enemy_distance=float(np.median(engaged)),
                  median_visible_enemy_distance_when_firing=float(np.median(firing)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(totals=totals, episodes=episodes),separators=(",",":"))+"\n")
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
