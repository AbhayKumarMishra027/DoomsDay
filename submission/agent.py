"""Official read-only neural inference entry point."""
from pathlib import Path

import numpy as np
import torch

from submission.policy import choose, decode, load_policy, pack

WEIGHTS = Path(__file__).parent / "weights" / "dagger-round-3.pt"


class DoomAgent:
    def __init__(self, observation_space, action_space, device):
        if action_space.shape != (9,):
            raise ValueError("Expected MultiBinary(9)")
        torch.set_num_threads(1)
        self.device = torch.device(device)
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        self.policy = load_policy(checkpoint).to(self.device)
        self.temperature = checkpoint.get("temperature", 0.0)
        self.generator = torch.Generator(device=self.device)
        self.reset()

    def reset(self):
        self.generator.manual_seed(1729)
        self.hidden = self.policy.initial(1, self.device)
        self.previous = torch.zeros(1, 9, device=self.device)

    @torch.inference_mode()
    def act(self, observation):
        inputs = pack([observation], self.device, getattr(self.policy, "visual", None))
        logits, _, self.hidden = self.policy(inputs, self.previous, self.hidden)
        self.previous = decode(choose(logits, self.temperature, self.generator))
        return self.previous[0].cpu().numpy().astype(np.int8)
