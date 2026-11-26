"""Custom recurrent PPO rollout collection, updates and held-out selection."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

from doom_env import make_env
import numpy as np
import torch
from torch.nn import functional as F

from submission.policy import SpatialPolicy, choose, decode, distribution, pack
from training.maps import ROOT, scenarios
from training.rewards import Episode, RewardConfig

WEIGHTS = ROOT / "submission" / "weights" / "best.pt"
TIERS = (1, 1, 2, 3, 4)
REWARDS = RewardConfig()


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def gae(reward, value, next_value, boundary, gamma=.995, lam=.95):
    advantages = torch.empty_like(reward)
    tail = torch.zeros_like(reward[0])
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value[t] - value[t]
        tail = delta + gamma * lam * (~boundary[t]) * tail
        advantages[t] = tail
    return advantages


def bootstrap_values(values, final, terminated, truncated):
    shifted = torch.cat((values[1:], final.unsqueeze(0)))
    # The wrapper repeats the last observation on timeout, without a new state
    # to advance the recurrent encoder. Approximate its value with V(s_t).
    return torch.where(truncated, values, shifted).masked_fill(terminated, 0)


class RolloutEnv:
    def __init__(self, maps, rng, reward_config, start_stage=1, ticks=None, combat_mix=0.0,
                 render_buffers=False, public=(), public_mix=0.0):
        self.maps, self.rng, self.level = maps, rng, start_stage
        self.ticks = ticks
        self.combat_mix = combat_mix
        self.render_buffers = render_buffers
        self.public, self.public_mix = public, public_mix
        self.reward_config = reward_config
        self.env = None
        self.path = None
        self.restart()

    def restart(self):
        tier = self.level if self.rng.random() < .7 else self.rng.randint(1, self.level)
        if self.combat_mix and self.level >= 2 and self.rng.random() < self.combat_mix:
            tier = 2
        public = self.public_mix and self.rng.random() < self.public_mix
        scenario = self.rng.choice(self.public if public else self.maps[tier])
        path, map_name = (scenario, "MAP01") if isinstance(scenario, Path) else scenario
        if self.path != path or self.map_name != map_name:
            if self.env is not None:
                self.env.close()
            self.env = make_env(path, map_name, episode_ticks=self.ticks or (700 if tier < 3 else 1400),
                                render_buffers=self.render_buffers)
            self.path, self.map_name = path, map_name
        self.obs, _ = self.env.reset(seed=self.rng.randrange(2**30))
        sidecar = path.with_suffix(".json")
        goals = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None
        self.episode = Episode(self.env.privileged_state(), self.obs, goals)

    def step(self, action, novelty):
        obs, _, term, trunc, _ = self.env.step(action)
        self.obs = obs
        reward = self.episode.step(self.env.privileged_state(), obs, action, self.reward_config, novelty)
        return reward, term, trunc


@torch.inference_mode()
def evaluate(policy, device, maps, seeds=(41, ), temperature=0.0, selection=False, ticks_override=None):
    rows = []
    visual = getattr(policy, "visual", None)
    for tier, path, *map_name in maps:
        ticks = ticks_override or ((700 if tier < 3 else 1400) if selection else 2100)
        env = make_env(path, *(map_name or ["MAP01"]), episode_ticks=ticks, render_buffers=bool(visual))
        try:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                hidden = policy.initial(1, device)
                previous = torch.zeros(1, 9, device=device)
                generator = torch.Generator(device=device).manual_seed(1729)
                episode = Episode(env.privileged_state(), obs)
                elapsed = []
                while True:
                    start = time.perf_counter()
                    logits, _, hidden = policy(pack([obs], device, visual), previous, hidden)
                    action = choose(logits, temperature, generator)
                    previous = decode(action)
                    buttons = previous[0].cpu().numpy().astype(np.int8)
                    elapsed.append((time.perf_counter() - start) * 1000)
                    obs, _, term, trunc, _ = env.step(buttons)
                    episode.step(env.privileged_state(), obs, buttons, REWARDS, 0)
                    if term or trunc:
                        break
                rows.append(dict(tier=tier, map=path.name, map_name=env.map_name,
                                 seed=seed, **episode.metrics(),
                                 mean_ms=float(np.mean(elapsed)), max_ms=max(elapsed)))
        finally:
            env.close()
    proxy = float(np.average([row["proxy"] for row in rows],
                             weights=[TIERS[row["tier"] - 1] for row in rows]))
    return proxy, rows


def collect(policy, envs, previous, hidden, steps, device, novelty):
    data = []
    episodes = []
    visual = getattr(policy, "visual", None)
    for _ in range(steps):
        obs = pack([env.obs for env in envs], device, visual)
        logits, values, next_hidden = policy(obs, previous, hidden)
        actions, log_probs, _ = distribution(logits)
        next_previous = decode(actions)
        transitions = [env.step(action, novelty)
                       for env, action in zip(envs, next_previous.cpu().numpy().astype(np.int8))]
        rewards, terminated, truncated = [torch.as_tensor(x, device=device) for x in zip(*transitions)]
        boundary = terminated | truncated
        data.append((obs, previous, hidden, actions, log_probs, values, rewards, terminated, truncated))
        for env, (_, term, trunc) in zip(envs, transitions):
            if term or trunc:
                episodes.append(dict(level=env.level, map=env.path.name, **env.episode.metrics(),
                                     components=env.episode.totals))
                env.restart()
        previous = next_previous.masked_fill(boundary[:, None], 0)
        hidden = next_hidden.masked_fill(boundary[:, None], 0)
    obs = tuple(torch.stack(column) for column in zip(*(row[0] for row in data)))
    _, final_value, _ = policy(pack([env.obs for env in envs], device, visual), previous, hidden)
    *inputs, terminated, truncated = (torch.stack(column) for column in zip(*(row[1:] for row in data)))
    bootstrap = bootstrap_values(inputs[-2], final_value, terminated, truncated)
    inputs = (*inputs, bootstrap, terminated | truncated)
    return obs, inputs, previous, hidden, episodes


def update(policy, optimizer, obs, inputs, seq, epochs, rng, entropy_weight,
           imitation=None, imitation_weight=0.0, diagnostics=None):
    previous, hidden, actions, old_log, values, rewards, next_values, boundary = inputs
    advantages = gae(rewards, values, next_values, boundary)
    targets = advantages + values
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    steps, envs = rewards.shape
    chunks = [(t, e) for t in range(0, steps, seq) for e in range(envs)]
    losses = []
    kl_samples = []
    for _ in range(epochs):
        rng.shuffle(chunks)
        for first in range(0, len(chunks), 16):
            selection = chunks[first:first + 16]
            t, e = zip(*selection)
            t = torch.as_tensor(t, device=rewards.device)[None] + torch.arange(seq, device=rewards.device)[:, None]
            e = torch.as_tensor(e, device=rewards.device)[None]
            batch = len(selection)
            flat = [x[t, e].flatten(0, 1) for x in obs]
            features = policy.encode(flat).reshape(seq, batch, -1)
            h = hidden[t[0], e[0]]
            log_probs, new_values, entropies = [], [], []
            for i in range(seq):
                if i:
                    h = h.masked_fill(boundary[t[i - 1], e[0], None], 0)
                logits, value, h = policy.step_encoded(features[i], previous[t[i], e[0]], h)
                _, log_prob, entropy = distribution(logits, actions[t[i], e[0]])
                log_probs.append(log_prob)
                new_values.append(value)
                entropies.append(entropy)
            log_ratio = torch.stack(log_probs) - old_log[t, e]
            ratio = log_ratio.exp()
            adv = advantages[t, e]
            actor = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            critic = .5 * (torch.stack(new_values) - targets[t, e]).square().mean()
            entropy = torch.stack(entropies).mean()
            loss = actor + .5 * critic - entropy_weight * entropy
            if imitation is not None and imitation_weight:
                demo_obs, demo_previous, demo_actions = imitation
                indices = torch.randint(len(demo_actions), (64,), device=rewards.device)
                logits, _, _ = policy([field[indices] for field in demo_obs],
                                      demo_previous[indices], policy.initial(64, rewards.device))
                anchor = sum(F.cross_entropy(head, demo_actions[indices, i])
                             for i, head in enumerate(logits)) / len(logits)
                loss = loss + imitation_weight * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
            if diagnostics is not None:
                kl_samples.append(float((ratio - 1 - log_ratio).detach().mean()))
    if diagnostics is not None:
        diagnostics["approx_kl"] = float(np.mean(kl_samples))
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--stop-after", type=int, help="Pause at this update without changing the schedule")
    parser.add_argument("--greedy-until", type=int, default=0, help="Use only greedy selection through this update")
    parser.add_argument("--envs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--sequence", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--feedforward", action="store_true")
    parser.add_argument("--no-novelty", action="store_true")
    parser.add_argument("--reward-config", type=Path, help="JSON object overriding RewardConfig fields")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--start-stage", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--episode-ticks", type=int)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--maps", choices=("legacy", "diverse", "exploration", "skills"), default="legacy")
    parser.add_argument("--visit-memory", action="store_true")
    parser.add_argument("--visual", choices=("rgb", "rgbd"))
    parser.add_argument("--demo", type=Path, help="Training demonstration NPZ for a decaying BC anchor")
    parser.add_argument("--imitation-weight", type=float, default=.4)
    parser.add_argument("--combat-mix", type=float, default=0)
    parser.add_argument("--public-mix", type=float, default=0,
                        help="Fraction of rollouts started on public training levels MAP05/06/11/12")
    parser.add_argument("--absolute-stage-schedule", action="store_true",
                        help="Replay the original stage/5 advancement schedule")
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--weights", type=Path, help="Candidate output (defaults to --run/best.pt)")
    args = parser.parse_args()
    args.weights = args.weights or args.run / "best.pt"
    if args.weights.resolve().is_relative_to(WEIGHTS.parent):
        parser.error("train to a candidate path first; the deployed checkpoint is reserved")
    if min(args.updates, args.steps, args.sequence, args.envs, args.eval_every, args.epochs) < 1 or args.steps % args.sequence:
        parser.error("positive budgets required, and --steps must be divisible by --sequence")
    stop = args.updates if args.stop_after is None else args.stop_after
    if not 1 <= stop <= args.updates or args.greedy_until < 0:
        parser.error("invalid stop or greedy selection update")
    if ((args.resume and args.init_weights) or (args.episode_ticks is not None and args.episode_ticks < 4)
            or not 0 <= args.combat_mix <= 1 or not 0 <= args.public_mix <= 1):
        parser.error("invalid resume or episode budget")
    if args.demo and (args.visit_memory or not args.feedforward):
        parser.error("unsequenced demonstration anchors require a feedforward policy")
    overrides = json.loads(args.reward_config.read_text(encoding="utf-8")) if args.reward_config else {}
    reward_config = RewardConfig(**overrides)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    architecture = dict(recurrent=not args.feedforward)
    if args.visit_memory:
        architecture["visit_memory"] = True
    if args.visual:
        architecture["visual"] = args.visual
    policy = SpatialPolicy(**architecture).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    imitation = None
    if args.demo:
        from training.imitation import data as demonstration_data

        fields, previous_demo, actions_demo, _ = demonstration_data(args.demo, args.visual)
        imitation = ([field.to(device) for field in fields], previous_demo.to(device), actions_demo.to(device))
    last = args.run / "latest.pt"
    args.run.mkdir(parents=True, exist_ok=True)
    best, start, stage = -float("inf"), 0, args.start_stage
    if args.init_weights:
        state = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        source_architecture = state["architecture"]
        graft = args.visit_memory and source_architecture == {k: v for k, v in architecture.items()
                                                               if k != "visit_memory"}
        if source_architecture != architecture and not graft:
            parser.error("initial checkpoint architecture does not match the run")
        missing, unexpected = policy.load_state_dict(state["model"], strict=not graft)
        if graft and (unexpected or set(missing) != {
            "visit_metric", "visit_context.0.weight", "visit_context.0.bias",
            "visit_context.2.weight", "visit_context.2.bias",
        }):
            parser.error("visit memory graft produced incompatible parameters")
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["architecture"] != architecture:
            parser.error("resume architecture does not match the run")
        policy.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, stage = state["update"], state["best"], state["stage"]
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    (args.run / "config.json").write_text(json.dumps(dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rewards=asdict(reward_config), device=str(device), architecture=architecture, resumed_from=start,
    ), indent=2), encoding="utf-8")
    if args.maps == "skills":
        from training.skills import curriculum as skill_curriculum, scenarios as skill_scenarios

        train_maps = skill_curriculum(args.run / "maps")
        holdout = [(tier, path) for _, tier, _, path, _ in skill_scenarios("dev", args.run / "maps", 2)]
    elif args.maps in ("diverse", "exploration"):
        from training.diverse import curriculum, scenarios as diverse_scenarios

        if args.maps == "exploration":
            from training.exploration_maps import curriculum
        train_maps = curriculum(args.run / "maps")
        holdout = list(diverse_scenarios("dev", args.run / "maps"))
    else:
        train_maps = {tier: [] for tier in range(1, 6)}
        for tier, path in scenarios("train", args.run / "maps"):
            train_maps[tier].append(path)
        holdout = list(scenarios("holdout", args.run / "maps"))
    envs = []
    public = ()
    if args.public_mix:
        from doom_env.wrapper import IWAD

        public = tuple((Path(IWAD), f"MAP{index:02}") for index in (5, 6, 11, 12))
    try:
        for _ in range(args.envs):
            envs.append(RolloutEnv(train_maps, rng, reward_config, stage, args.episode_ticks, args.combat_mix,
                                   bool(args.visual), public, args.public_mix))
        previous = torch.zeros(args.envs, 9, device=device)
        hidden = policy.initial(args.envs, device)
        for index in range(start + 1, stop + 1):
            tick = time.perf_counter()
            progress = (index - 1) / args.updates
            novelty = 0 if args.no_novelty else 1 - .85 * progress
            optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - .9 * progress)
            for env in envs:
                env.level = stage
            with torch.no_grad():
                obs, inputs, previous, hidden, episodes = collect(
                    policy, envs, previous, hidden, args.steps, device, novelty
                )
            diagnostics = {}
            loss = update(policy, optimizer, obs, inputs, args.sequence, args.epochs, rng,
                          .028 * (1 - .65 * progress), imitation, args.imitation_weight * (1 - .85 * progress),
                          diagnostics)
            report = dict(update=index, decisions=index * args.envs * args.steps,
                          stage=stage, loss=loss, seconds=round(time.perf_counter() - tick, 2),
                          episodes=episodes, **diagnostics)
            if index == 1 or index % args.eval_every == 0 or index == args.updates:
                candidates = []
                temperatures = (0.0,) if index <= args.greedy_until else (
                    (0.0, 0.35, 0.55) if args.demo else (0.0, 0.75))
                for temperature in temperatures:
                    proxy, rows = evaluate(policy, device, holdout, temperature=temperature,
                                           selection=True, ticks_override=args.episode_ticks)
                    candidates.append((proxy, temperature, rows))
                proxy, temperature, rows = max(candidates, key=lambda row: row[0])
                report.update(proxy=proxy, temperature=temperature, evaluation=rows,
                              selection_proxies={str(t): p for p, t, _ in candidates})
                if proxy > best:
                    best = proxy
                    save(args.weights, dict(model=policy.state_dict(), architecture=architecture,
                                            update=index, proxy=proxy, temperature=temperature))
                current = [row for row in rows if row["tier"] == stage]
                scheduled = (stage / 5 if args.absolute_stage_schedule else
                             (stage - args.start_stage + 1) / (6 - args.start_stage))
                if stage < 5 and ((current and np.mean([row["exit"] for row in current]) >= .5)
                                  or index / args.updates >= scheduled):
                    stage += 1
            save(last, dict(model=policy.state_dict(), architecture=architecture, update=index,
                            optimizer=optimizer.state_dict(), best=best, stage=stage, rng=rng.getstate(),
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else []))
            with (args.run / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(report) + "\n")
            print({k: v for k, v in report.items() if k not in ("episodes", "evaluation")},
                  "exits", sum(x["exit"] for x in episodes), "/", len(episodes), flush=True)
    finally:
        for env in envs:
            env.env.close()


if __name__ == "__main__":
    main()
