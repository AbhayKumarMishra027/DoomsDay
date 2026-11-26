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


class RolloutEnv:
    def __init__(self, maps, rng, reward_config):
        self.maps, self.rng, self.level = maps, rng, 1
        self.reward_config = reward_config
        self.env = None
        self.path = None
        self.restart()

    def restart(self):
        tier = self.level if self.rng.random() < .7 else self.rng.randint(1, self.level)
        path = self.rng.choice(self.maps[tier])
        if self.path != path:
            if self.env is not None:
                self.env.close()
            self.env = make_env(path, episode_ticks=700 if tier < 3 else 1400, render_buffers=False)
            self.path = path
        self.obs, _ = self.env.reset(seed=self.rng.randrange(2**30))
        goals = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.episode = Episode(self.env.privileged_state(), self.obs, goals)

    def step(self, action, novelty):
        obs, _, term, trunc, _ = self.env.step(action)
        self.obs = obs
        reward = self.episode.step(self.env.privileged_state(), obs, action, self.reward_config, novelty)
        return reward, term, trunc


@torch.inference_mode()
def evaluate(policy, device, maps, seeds=(41, ), temperature=0.0, selection=False):
    rows = []
    for tier, path, *map_name in maps:
        ticks = (700 if tier < 3 else 1400) if selection else 2100
        env = make_env(path, *(map_name or ["MAP01"]), episode_ticks=ticks, render_buffers=False)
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
                    logits, _, hidden = policy(pack([obs], device), previous, hidden)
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
    for _ in range(steps):
        obs = pack([env.obs for env in envs], device)
        logits, values, next_hidden = policy(obs, previous, hidden)
        actions, log_probs, _ = distribution(logits)
        next_previous = decode(actions)
        transitions = [env.step(action, novelty)
                       for env, action in zip(envs, next_previous.cpu().numpy().astype(np.int8))]
        rewards, terminated, truncated = [torch.as_tensor(x, device=device) for x in zip(*transitions)]
        # The wrapper returns the last available observation on timeout.
        # Use the critic at that observation as the truncation bootstrap.
        _, bootstrap, _ = policy(pack([env.obs for env in envs], device), next_previous, next_hidden)
        boundary = terminated | truncated
        data.append((obs, previous, hidden, actions, log_probs, values, rewards,
                     bootstrap.masked_fill(terminated, 0), boundary))
        for env, (_, term, trunc) in zip(envs, transitions):
            if term or trunc:
                episodes.append(dict(level=env.level, map=env.path.name, **env.episode.metrics(),
                                     components=env.episode.totals))
                env.restart()
        previous = next_previous.masked_fill(boundary[:, None], 0)
        hidden = next_hidden.masked_fill(boundary[:, None], 0)
    obs = tuple(torch.stack(column) for column in zip(*(row[0] for row in data)))
    inputs = tuple(torch.stack(column) for column in zip(*(row[1:] for row in data)))
    return obs, inputs, previous, hidden, episodes


def update(policy, optimizer, obs, inputs, seq, epochs, rng, entropy_weight):
    previous, hidden, actions, old_log, values, rewards, next_values, boundary = inputs
    advantages = gae(rewards, values, next_values, boundary)
    targets = advantages + values
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    steps, envs = rewards.shape
    chunks = [(t, e) for t in range(0, steps, seq) for e in range(envs)]
    losses = []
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
            ratio = (torch.stack(log_probs) - old_log[t, e]).exp()
            adv = advantages[t, e]
            actor = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            critic = .5 * (torch.stack(new_values) - targets[t, e]).square().mean()
            entropy = torch.stack(entropies).mean()
            loss = actor + .5 * critic - entropy_weight * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            losses.append(float(loss.detach()))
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
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "main")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    if min(args.updates, args.steps, args.sequence, args.envs, args.eval_every, args.epochs) < 1 or args.steps % args.sequence:
        parser.error("positive budgets required, and --steps must be divisible by --sequence")
    stop = args.updates if args.stop_after is None else args.stop_after
    if not 1 <= stop <= args.updates or args.greedy_until < 0:
        parser.error("invalid stop or greedy selection update")
    overrides = json.loads(args.reward_config.read_text(encoding="utf-8")) if args.reward_config else {}
    reward_config = RewardConfig(**overrides)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    architecture = dict(recurrent=not args.feedforward)
    policy = SpatialPolicy(**architecture).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    last = args.run / "latest.pt"
    args.run.mkdir(parents=True, exist_ok=True)
    best, start, stage = -float("inf"), 0, 1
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
    train_maps = dict((tier, []) for tier in range(1, 6))
    for tier, path in scenarios("train", args.run / "maps"):
        train_maps[tier].append(path)
    holdout = list(scenarios("holdout", args.run / "maps"))
    envs = []
    try:
        for _ in range(args.envs):
            envs.append(RolloutEnv(train_maps, rng, reward_config))
        previous = torch.zeros(args.envs, 9, device=device)
        hidden = policy.initial(args.envs, device)
        for index in range(start + 1, stop + 1):
            tick = time.perf_counter()
            progress = (index - 1) / args.updates
            novelty = 0 if args.no_novelty else 1 - .85 * progress
            optimizer.param_groups[0]["lr"] = 3e-4 * (1 - .9 * progress)
            for env in envs:
                env.level = stage
            with torch.no_grad():
                obs, inputs, previous, hidden, episodes = collect(
                    policy, envs, previous, hidden, args.steps, device, novelty
                )
            loss = update(policy, optimizer, obs, inputs, args.sequence, args.epochs, rng,
                          .028 * (1 - .65 * progress))
            report = dict(update=index, decisions=index * args.envs * args.steps,
                          stage=stage, loss=loss, seconds=round(time.perf_counter() - tick, 2),
                          episodes=episodes)
            if index == 1 or index % args.eval_every == 0 or index == args.updates:
                candidates = []
                temperatures = (0.0,) if index <= args.greedy_until else (0.0, 0.75)
                for temperature in temperatures:
                    proxy, rows = evaluate(policy, device, holdout, temperature=temperature,
                                           selection=True)
                    candidates.append((proxy, temperature, rows))
                proxy, temperature, rows = max(candidates, key=lambda row: row[0])
                report.update(proxy=proxy, temperature=temperature, evaluation=rows,
                              selection_proxies={str(t): p for p, t, _ in candidates})
                if proxy > best:
                    best = proxy
                    save(args.weights, dict(model=policy.state_dict(), architecture=architecture,
                                            update=index, proxy=proxy, temperature=temperature))
                current = [row for row in rows if row["tier"] == stage]
                if stage < 5 and (np.mean([row["exit"] for row in current]) >= .5
                                  or index / args.updates >= stage / 5):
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
