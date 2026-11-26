"""Spatial encoders and factorized policy for contract 1.0.0-draft."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

HEAD_SIZES = (3, 3, 3, 2, 2, 2)


def pack(observations, device):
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
    def __init__(self, recurrent=True):
        super().__init__()
        self.recurrent = recurrent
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
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def initial(self, batch, device):
        return torch.zeros(batch, 96, device=device)

    def encode(self, observations):
        distance, hits, features, types, mask, vitals = observations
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
        return torch.cat((spatial, entity_summary, vitals), -1)

    def step_encoded(self, encoded, previous, hidden):
        latent = self.fuse(torch.cat((encoded, previous), -1))
        if self.gru is not None:
            latent = self.gru(latent, hidden)
        return self.actor(latent).split(HEAD_SIZES, -1), self.critic(latent).squeeze(-1), latent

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
