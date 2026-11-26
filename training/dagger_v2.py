"""Training-only DAgger. Runtime checkpoints contain only the existing spatial network."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

from doom_env import make_env
import numpy as np
import torch

from submission.policy import choose, decode, load_policy, pack
from training.check_maps import route
from training.diverse import DIRECTIONS
from training.imitation import encode_demos, fit
from training.rewards import Episode, RewardConfig
from training.train import WEIGHTS
from training.v2_scenarios import scenarios

ANGLES = np.arange(64) * (math.tau / 64)
LEARNER = None


def start_worker(checkpoint):
    global LEARNER
    torch.set_num_threads(1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    LEARNER = load_policy(state), state.get("temperature", .75)


class Expert:
    """Oracle labels are available only during data collection and never serialized as features."""

    def __init__(self, plan, seed):
        self.plan = plan
        self.rng = np.random.default_rng(seed)
        self.visits = Counter()
        self.yaw_goal = None
        self.last_use = -100
        self.last_switch = -100
        self.last_xy = None
        self.stuck = 0
        self.last_buttons = np.zeros(9,dtype=np.int8)

    def position(self, x, y, inverse=False):
        mirror, turns = self.plan["frame"]
        if inverse:
            for _ in range(turns):
                x, y = y, -x
            return x, y * mirror
        y *= mirror
        for _ in range(turns):
            x, y = -y, x
        return x,y

    def room_target(self, state):
        p = self.plan
        width, height = p["width"], p["height"]
        x,y = self.position(state["x"], state["y"], inverse=True)
        room = math.floor(x/width), math.floor(y/height)
        rooms = set(p["rooms"])
        if room not in rooms:
            return None, False
        door, target = p["door"], p["exit"]
        switch_side, offset = 2, (0,0)
        interaction = True
        if door is not None:
            idx = p["rooms"].index(door)
            closed = state["sector_ceiling"][idx] - state["sector_floor"][idx] < 56
            if closed and room[0] < door[0]+1 and room != door:
                rooms.discard(door)
                if p["key"] and not state["keys"].any():
                    target, offset, interaction = p["key"], (-15,15), False
                elif p["switch"]:
                    target, switch_side = p["switch"]
                else:
                    target = (door[0]-1, door[1])
        try:
            if room != target:
                target = next(iter(route(room,target,rooms)))
                offset,interaction = (0,0),False
        except (KeyError,StopIteration):
            return None, False
        x,y = (target[0]+.5)*width+offset[0], (target[1]+.5)*height+offset[1]
        if interaction:
            dx,dy = DIRECTIONS[switch_side]
            x,y = x+dx*width/2, y+dy*height/2
        return self.position(x,y), interaction

    def fallback_yaw(self, state, distance, hits, step):
        angle = state["angle"]
        if self.yaw_goal is None or step % 8 == 0 or self.stuck > 2:
            angles = ANGLES + np.radians(angle)
            lengths = np.minimum(distance, 125)
            cells = np.floor(np.stack((state["x"]+lengths*np.cos(angles),
                                         state["y"]+lengths*np.sin(angles)),1)/64).astype(int)
            familiarity = np.array([self.visits[tuple(cell)] for cell in cells])
            doors = (hits == 2) | ((hits == 3) & state["keys"].any())
            best = np.argmax(.016*lengths - .52*np.log1p(familiarity) + .28*np.cos(ANGLES)
                             + .55*doors - 3*(distance < 30) + self.rng.random(64)*.18)
            self.yaw_goal = angle + np.degrees(ANGLES[best])
        return (self.yaw_goal-angle+180)%360-180

    def label(self, obs, state, previous, step):
        if previous[7] and not self.last_buttons[7]:
            self.last_use = step-1
        if previous[8] and not self.last_buttons[8]:
            self.last_switch = step-1
        self.last_buttons = previous
        vitals = obs["vitals"]
        distance = obs["rays"]["distance"] * 1024
        hits = obs["rays"]["hit_type"]
        entities = obs["visible_entities"]
        mask, types, features = entities["mask"].astype(bool), entities["entity_type"], entities["features"]
        enemies = features[mask & np.isin(types,(1,2,3))]
        shots = features[mask & (types == 4)]
        xy = state["x"], state["y"]
        if self.last_xy is not None:
            stuck = bool(previous[:4].any()) and math.dist(self.last_xy, xy) < 1
            self.stuck = self.stuck+1 if stuck else 0
        self.last_xy = xy
        self.visits[Episode.cell(state)] += 1
        action = np.zeros(9,dtype=np.int8)
        side = 2 if distance[16] > distance[48] else 3
        for dist, sine, cosine, velocity_forward, velocity_right in shots:
            if velocity_forward >= -1 or dist > .22:
                continue
            eta = -(dist*1024*cosine)/velocity_forward
            crossing = -dist*1024*sine + eta*velocity_right
            if 0 < eta < 18 and abs(crossing) < 27:
                candidate = 2 if crossing >= 0 else 3
                if distance[16 if candidate==2 else 48] > 45:
                    side = candidate
                if distance[16 if side==2 else 48] > 40:
                    action[side] = 1
                break
        if len(enemies) and enemies[0,0] < .65:
            target, bearing = enemies[0,:2]
            if vitals[3] <= 0 and vitals[2] != 1:
                if not previous[8] and step-self.last_switch >= 10:
                    action[8] = 1
            else:
                if abs(bearing) > .16:
                    action[4 if bearing > 0 else 5] = 1
                elif vitals[2] != 1 or target < .075:
                    action[6] = 1
            if not action[2:4].any() and distance[16 if side == 2 else 48] > 45:
                action[side] = 1
            if not action[2:4].any() and target < .13 and distance[32] > 42:
                action[1] = 1
            if vitals[2] == 1 and target > .075 and abs(bearing) < .3 and distance[0] > 40:
                action[0],action[1] = 1,0
            return action,3
        items = features[mask & ((types==9) | ((types==5)&(vitals[0]<65))
                                 | ((types==7)&(vitals[4:8].sum()<16)))]
        target, interact = self.room_target(state) if self.plan else (None,False)
        if len(items) and items[0,0] < .155:
            dist,bearing = items[0,:2]
            error = math.degrees(math.asin(float(np.clip(bearing,-1,1))))
            interact = False
        elif target is not None:
            x,y = target[0]-xy[0],target[1]-xy[1]
            dist = math.hypot(x,y)/1024
            error = (math.degrees(math.atan2(y,x))-state["angle"]+180)%360-180
        else:
            error,dist = self.fallback_yaw(state,distance,hits,step),1
        near_door = (hits[0]==2 or (hits[0]==3 and state["keys"].any())) and distance[0]<62
        geometry_use = interact and dist*1024 < 53 and abs(error)<18
        if (geometry_use or near_door) and step-self.last_use>=22 and not previous[7]:
            action[7] = 1
            return action,2 if geometry_use else 1
        if abs(error) > 16:
            action[4 if error > 0 else 5] = 1
        if abs(error) < 27 and (distance[0]>24 or hits[0]==5) and not geometry_use:
            action[0] = 1
        if self.stuck > 2 and not action[2:4].any() and distance[16 if side==2 else 48]>40:
            action[side] = 1
        return action,0


@torch.inference_mode()
def collect_job(job):
    spec, beta, ticks = job
    task, _, seed, path, name, plan = spec
    policy, temperature = LEARNER
    expert = Expert(plan,seed)
    rng = np.random.default_rng(seed+13)
    generator = torch.Generator().manual_seed(seed+1729)
    env = make_env(path,name,episode_ticks=ticks,render_buffers=False)
    frames, targets, previous_actions, phases = [],[],[],[]
    changed = learner_steps = health_low = empty_ammo = 0
    try:
        obs,_ = env.reset(seed=seed)
        episode = Episode(env.privileged_state(),obs)
        hidden = policy.initial(1,"cpu")
        previous = torch.zeros(1,9)
        for step in range(math.ceil(ticks/4)):
            old = previous[0].numpy().astype(np.int8)
            label,phase = expert.label(obs,episode.before,old,step)
            logits,_,hidden = policy(pack([obs],"cpu"),previous,hidden)
            learned = decode(choose(logits,temperature,generator))[0].numpy().astype(np.int8)
            use_teacher = rng.random() < beta
            buttons = label if use_teacher else learned
            learner_steps += not use_teacher
            changed += not np.array_equal(learned,label)
            health_low += int(obs["vitals"][0] <= 30)
            empty_ammo += int(obs["vitals"][3] <= 0)
            frames.append(obs)
            targets.append(label)
            previous_actions.append(old)
            phases.append(phase)
            obs,_,term,trunc,_ = env.step(buttons)
            episode.step(env.privileged_state(),obs,buttons,RewardConfig(),0)
            previous = torch.from_numpy(buttons[None]).float()
            if term or trunc:
                break
        assert term or trunc
        stats = dict(task=task, map=path.name, level=name, seed=seed, decisions=len(frames),
                     learner_steps=learner_steps, disagreements=changed,
                     low_health_steps=health_low, empty_selected_ammo_steps=empty_ammo, **episode.metrics())
        return encode_demos(frames,targets,phases,previous_actions,include_pixels=False), stats
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("dagger","combat"), required=True)
    parser.add_argument("--base-demos", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--learner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(WEIGHTS.parent):
        parser.error("use an isolated training directory")
    args.output.mkdir(parents=True, exist_ok=False)
    initial, learner = args.initial, args.learner
    schedule = (.60,.25,0.) if args.kind=="dagger" else (.50,0.)
    all_batches, rounds = [],[]
    start = time.perf_counter()
    for index,beta in enumerate(schedule,1):
        begun = time.perf_counter()
        specs = list(scenarios(args.kind,args.output/"maps",10 if args.kind=="dagger" else 5,index))
        jobs = [(spec,beta,1400 if spec[-1] is not None else 2000) for spec in specs]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=start_worker,initargs=(learner,)) as pool:
            outputs = list(pool.map(collect_job,jobs))
        all_batches.extend(batch for batch,_ in outputs)
        dataset = args.output/f"aggregate-{index}.npz"
        arrays = [np.concatenate(columns) for columns in zip(*all_batches)]
        np.savez(dataset,*arrays)
        collect_seconds = time.perf_counter()-begun
        candidate = args.output/f"round-{index}.pt"
        fit(SimpleNamespace(threads=2,seed=321+index,visual=None,init_weights=initial,run=args.base_demos,
                            extra_demos=dataset,epochs=7,batch=128,aux=.1,output=candidate))
        initial = learner = candidate
        episodes = [row for _,row in outputs]
        recorded = dict(round=index, beta=beta, samples=len(arrays[0]), collect_seconds=collect_seconds,
                        total_seconds=time.perf_counter()-begun, episodes=episodes)
        rounds.append(recorded)
        (args.output/"training.json").write_text(json.dumps(dict(kind=args.kind,rounds=rounds,
               seconds=time.perf_counter()-start),indent=2)+"\n")
        print(args.kind,index,"collected",sum(e["decisions"] for e in episodes),
              "learner",sum(e["learner_steps"] for e in episodes), "exits",sum(e["exit"] for e in episodes),
              "seconds",round(recorded["total_seconds"],2),flush=True)


if __name__ == "__main__":
    main()
