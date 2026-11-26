"""Spatial encoders and factorized policy for contract 1.0.0-draft."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

HEAD_SIZES = (3, 3, 3, 2, 2, 2)
VISIT_SLOTS = 24
VISIT_FEATURES = 21
VISIT_STRIDE = 8


def pack(observations, device, visual=None):
    fields = (
        ("rays", "distance"), ("rays", "hit_type"),
        ("visible_entities", "features"), ("visible_entities", "entity_type"),
        ("visible_entities", "mask"), ("vitals",),
    )
    arrays = []
    for field in fields:
        values = [obs[field[0]][field[1]] if len(field) == 2 else obs[field[0]]
                  for obs in observations]
        arrays.append(torch.as_tensor(np.stack(values), device=device))
    if visual:
        pixels = np.stack([obs["rgb"][6:102:3, ::3] for obs in observations])
        if visual == "rgbd":
            depth = np.stack([obs["depth"][6:102:3, ::3] for obs in observations])
            pixels = np.concatenate((pixels, depth[..., None]), -1)
        arrays.append(torch.as_tensor(pixels, device=device))
    return tuple(arrays)


def decode(actions):
    """Three neutral/positive/negative axes, then attack/use/weapon buttons."""
    axes = actions[..., :3]
    movement = torch.stack((axes == 1, axes == 2), dim=-1).flatten(-2)
    return torch.cat((movement, actions[..., 3:]), dim=-1).float()


def distribution(logits, actions=None):
    heads = [Categorical(logits=head) for head in logits]
    if actions is None:
        actions = torch.stack([head.sample() for head in heads], -1)
    log_prob = sum(head.log_prob(action) for head, action in zip(heads, actions.unbind(-1)))
    entropy = sum(head.entropy() for head in heads)
    return actions, log_prob, entropy


def choose(logits, temperature, generator):
    if temperature == 0:
        return torch.stack([head.argmax(-1) for head in logits], -1)
    return torch.cat([torch.multinomial((head / temperature).softmax(-1), 1,
                                       generator=generator) for head in logits], -1)


class SpatialPolicy(nn.Module):
    def __init__(self, recurrent=True, visit_memory=False, visual=None):
        super().__init__()
        self.recurrent = recurrent
        self.visit_memory = visit_memory
        self.visual = visual
        self.ray_type = nn.Embedding(6, 4)
        self.rays = nn.Sequential(
            nn.Conv1d(5, 16, 5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(), nn.Conv1d(16, 24, 5, stride=2, padding=2, padding_mode="circular"),
            nn.SiLU(), nn.Flatten(), nn.Linear(24 * 16, 64), nn.SiLU(),
        )
        self.entity_type = nn.Embedding(12, 8, padding_idx=0)
        self.entities = nn.Sequential(nn.Linear(13, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.query = nn.Linear(64 + 24, 32)
        self.vitals = nn.Sequential(nn.Linear(17, 24), nn.SiLU())
        self.register_buffer("vital_scale", torch.tensor([100., 100., 7., 50., 50., 25., 10., 40.]
                                                         + [1.] * 6 + [16.] * 3))
        self.fuse = nn.Sequential(nn.Linear(64 + 32 + 24 + 9, 96), nn.LayerNorm(96), nn.SiLU())
        self.gru = nn.GRUCell(96, 96) if recurrent else None
        self.actor = nn.Linear(96, sum(HEAD_SIZES))
        self.critic = nn.Linear(96, 1)
        if visual:
            if visual not in ("rgb", "rgbd"):
                raise ValueError("Unknown visual input")
            self.pixels = nn.Sequential(
                nn.Conv2d(4 if visual == "rgbd" else 3, 12, 5, stride=2, padding=2), nn.SiLU(),
                nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((4, 7)), nn.Flatten(), nn.Linear(560, 96), nn.LayerNorm(96),
            )
        if visit_memory:
            self.visit_metric = nn.Parameter(torch.zeros(VISIT_FEATURES))
            self.visit_context = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 96))
            nn.init.zeros_(self.visit_context[-1].weight)
            nn.init.zeros_(self.visit_context[-1].bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def initial(self, batch, device):
        size = 96 + (VISIT_SLOTS * VISIT_FEATURES + 1 if self.visit_memory else 0)
        return torch.zeros(batch, size, device=device)

    @staticmethod
    def describe_place(distance, hits):
        # Circular Fourier magnitudes are invariant to a cyclic shift of the rays.
        groups = torch.stack((distance, ((hits == 2) | (hits == 3)).float(),
                              (hits == 1).float()), dim=1)
        return torch.fft.rfft(groups, dim=-1).abs()[..., :7].flatten(1) / distance.shape[-1]

    def encode(self, observations):
        distance, hits, features, types, mask, vitals = observations[:6]
        rays = torch.cat((distance.unsqueeze(-1).sqrt(), self.ray_type(hits.long())), -1)
        spatial = self.rays(rays.transpose(1, 2))
        vitals = self.vitals((vitals / self.vital_scale).clamp(-4, 4))
        valid = mask.bool().unsqueeze(-1)
        features = torch.where(valid, features, 0)
        scale = (1, 1, 1, 1 / 16, 1 / 16)
        features = features * features.new_tensor(scale)
        entities = self.entities(torch.cat((features.clamp(-4, 4), self.entity_type(types.long())), -1))
        query = self.query(torch.cat((spatial, vitals), -1)).unsqueeze(1)
        scores = (entities * query).sum(-1, keepdim=True) / 32 ** 0.5
        weights = torch.softmax(scores.masked_fill(~valid, -1e4), dim=1) * valid
        entity_summary = (weights * entities).sum(1)
        encoded = torch.cat((spatial, entity_summary, vitals), -1)
        if self.visit_memory:
            encoded = torch.cat((encoded, self.describe_place(distance, hits)), -1)
        if self.visual:
            pixels = observations[6].permute(0, 3, 1, 2).float() / 255
            encoded = torch.cat((encoded, self.pixels(pixels)), -1)
        return encoded

    def visit(self, descriptor, hidden):
        history = hidden[:, 96:-1].reshape(-1, VISIT_SLOTS, VISIT_FEATURES)
        count = hidden[:, -1:]
        indices = torch.arange(VISIT_SLOTS, device=hidden.device)
        valid = indices < ((count + VISIT_STRIDE - 1) // VISIT_STRIDE)
        distance = ((history - descriptor[:, None]).square() *
                    F.softplus(self.visit_metric)).sum(-1)
        similarity = torch.exp(-24 * distance)
        stats = []
        for start, end in ((0, 4), (4, 12), (12, VISIT_SLOTS)):
            matched = similarity[:, start:end] * valid[:, start:end]
            stats.extend((matched.amax(1), matched.sum(1) / valid[:, start:end].sum(1).clamp_min(1),
                          valid[:, start:end].float().mean(1)))
        context = self.visit_context(torch.stack(stats, dim=-1))
        inserted = torch.cat((descriptor[:, None], history[:, :-1]), dim=1)
        history = torch.where((count % VISIT_STRIDE == 0)[:, :, None], inserted, history)
        return context, torch.cat((history.flatten(1), count + 1), -1)

    def step_encoded(self, encoded, previous, hidden):
        if self.visual:
            encoded, pixel_context = encoded[..., :-96], encoded[..., -96:]
        if self.visit_memory:
            encoded, descriptor = encoded.split((120, VISIT_FEATURES), -1)
            context, history = self.visit(descriptor, hidden)
        latent = self.fuse(torch.cat((encoded, previous), -1))
        if self.visual:
            latent = latent + pixel_context
        if self.visit_memory:
            latent = latent + context
        if self.gru is not None:
            latent = self.gru(latent, hidden[:, :96])
        state = torch.cat((latent, history), -1) if self.visit_memory else latent
        return self.actor(latent).split(HEAD_SIZES, -1), self.critic(latent).squeeze(-1), state

    def forward(self, observations, previous, hidden):
        return self.step_encoded(self.encode(observations), previous, hidden)


class PolicyBlend(nn.Module):
    """Fixed-weight combination of learned logits with independent recurrent state."""

    def __init__(self, architectures, weights):
        super().__init__()
        self.members = nn.ModuleList(SpatialPolicy(**item) for item in architectures)
        self.weights = tuple(weights)

    def initial(self, batch, device):
        return torch.stack([model.initial(batch, device) for model in self.members])

    def forward(self, observations, previous, hidden):
        results = [model(observations, previous, state)
                   for model, state in zip(self.members, hidden)]
        logits, values, states = zip(*results)
        combined = tuple(sum(weight * head for weight, head in zip(self.weights, heads))
                         for heads in zip(*logits))
        value = sum(weight * prediction for weight, prediction in zip(self.weights, values))
        return combined, value, torch.stack(states)


def load_policy(checkpoint):
    architecture = checkpoint["architecture"]
    model = PolicyBlend(**architecture) if "architectures" in architecture else SpatialPolicy(**architecture)
    model.load_state_dict(checkpoint["model"])
    return model.eval()
