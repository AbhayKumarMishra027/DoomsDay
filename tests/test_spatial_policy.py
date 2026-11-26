"""Focused contract and recurrent PPO regression tests."""
import numpy as np
import torch
from doom_env import action_space, observation_space

from submission import agent
from submission.policy import PolicyBlend, SpatialPolicy, decode, distribution, pack
from training.train import gae, update


def test_policy_empty_entities_and_actions():
    torch.set_num_threads(1)
    sample = observation_space().sample()
    sample["visible_entities"]["mask"][:] = 0
    policy = SpatialPolicy()
    hidden = policy.initial(1, "cpu")
    inputs = pack([sample], "cpu")
    logits, value, next_hidden = policy(inputs, torch.zeros(1, 9), hidden)
    assert torch.isfinite(value).all()
    assert not torch.equal(next_hidden, hidden)
    buttons = decode(distribution(logits)[0]).detach().numpy()[0]
    assert buttons.shape == (9,)
    assert np.isin(buttons, [0, 1]).all()
    assert (buttons[:6].reshape(3, 2).sum(axis=1) <= 1).all()


def test_gae_stops_at_boundary_but_includes_truncation_bootstrap():
    result = gae(torch.tensor([[1.], [20.]]), torch.zeros(2, 1), torch.tensor([[2.], [0.]]),
                 torch.tensor([[True], [True]]), gamma=.5)
    torch.testing.assert_close(result, torch.tensor([[2.], [20.]]))


def test_agent_reset_replays_first_action(tmp_path, monkeypatch):
    checkpoint = tmp_path / "weights.pt"
    torch.save(dict(architecture={"recurrent": True}, model=SpatialPolicy().state_dict(),
                    temperature=.75), checkpoint)
    monkeypatch.setattr(agent, "WEIGHTS", checkpoint)
    policy = agent.DoomAgent(observation_space(), action_space(), "cpu")
    obs = observation_space().sample()
    first = policy.act(obs)
    assert action_space().contains(first)
    policy.act(obs)
    policy.reset()
    assert torch.count_nonzero(policy.hidden) == 0
    assert torch.count_nonzero(policy.previous) == 0
    np.testing.assert_array_equal(policy.act(obs), first)


def test_blend_adds_member_logits_and_keeps_separate_states():
    torch.set_num_threads(1)
    model = PolicyBlend([{"recurrent": True}, {"recurrent": False}], [.25, .75])
    encoded = pack([observation_space().sample()], "cpu")
    previous = torch.zeros(1, 9)
    hidden = model.initial(1, "cpu")
    logits, _, states = model(encoded, previous, hidden)
    first, second = [member(encoded, previous, state)[0]
                     for member, state in zip(model.members, hidden)]
    for actual, a, b in zip(logits, first, second):
        torch.testing.assert_close(actual, .25 * a + .75 * b)
    assert states.shape == (2, 1, 96)


def test_ppo_sequence_with_reset_learns():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    from random import Random

    policy = SpatialPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    obs = pack([observation_space().sample() for _ in range(8)], "cpu")
    previous = torch.zeros(4, 2, 9)
    hidden = torch.zeros(4, 2, 96)
    with torch.no_grad():
        logits, values, _ = policy(obs, previous.flatten(0, 1), hidden.flatten(0, 1))
        actions, log_prob, _ = distribution(logits)
    values = values.reshape(4, 2)
    target_inputs = (previous, hidden, actions.reshape(4, 2, -1), log_prob.reshape(4, 2),
                     values, torch.ones(4, 2), torch.zeros_like(values),
                     torch.tensor([[False, False], [True, False], [False, False], [True, True]]))
    before = policy.actor.weight.detach().clone()
    loss = update(policy, optimizer, tuple(x.reshape(4, 2, *x.shape[1:]) for x in obs),
                  target_inputs, 4, 2, Random(0), .02)
    assert np.isfinite(loss)
    assert not torch.equal(policy.actor.weight, before)
