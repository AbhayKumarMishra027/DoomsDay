import numpy as np
import torch
from doom_env import observation_space

from submission.policy import SpatialPolicy, pack
from training.train import bootstrap_values


def test_time_limit_does_not_bootstrap_from_reset_or_advance_stale_recurrence():
    values = torch.tensor([[1., 10., 20.], [2., 11., 21.]])
    final = torch.tensor([3., 12., 22.])
    terminated = torch.tensor([[False, True, False], [False, False, False]])
    truncated = torch.tensor([[False, False, True], [False, False, True]])
    expected = torch.tensor([[2., 0., 20.], [3., 12., 21.]])
    torch.testing.assert_close(bootstrap_values(values, final, terminated, truncated), expected)


def test_visual_policy_uses_only_official_buffers_and_changes_prediction():
    torch.set_num_threads(1)
    observation = observation_space().sample()
    observation["rgb"] = np.zeros_like(observation["rgb"])
    observation["depth"] = np.zeros_like(observation["depth"])
    policy = SpatialPolicy(recurrent=False, visual="rgbd")
    previous = torch.zeros(1, 9)
    hidden = policy.initial(1, "cpu")
    original = pack([observation], "cpu", "rgbd")
    observation["depth"].fill(255)
    changed = pack([observation], "cpu", "rgbd")
    assert original[-1].shape == (1, 32, 54, 4)
    assert torch.equal(original[-1][..., :3], changed[-1][..., :3])
    with torch.no_grad():
        logits_a, _, _ = policy(original, previous, hidden)
        logits_b, _, _ = policy(changed, previous, hidden)
    assert any(not torch.equal(a, b) for a, b in zip(logits_a, logits_b))
