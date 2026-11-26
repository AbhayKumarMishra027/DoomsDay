import torch
from doom_env import action_space, observation_space

from submission import agent
from submission.policy import SpatialPolicy, pack
from training.diagnose import revisit_context


def test_place_descriptor_is_rotation_invariant():
    distances = torch.rand(2, 64)
    hits = torch.randint(0, 6, (2, 64))
    a = SpatialPolicy.describe_place(distances, hits)
    b = SpatialPolicy.describe_place(distances.roll(13, 1), hits.roll(13, 1))
    torch.testing.assert_close(a, b)


def test_visit_memory_preserves_warm_start_and_is_cleared_by_agent(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    baseline = SpatialPolicy(recurrent=False)
    memory = SpatialPolicy(recurrent=False, visit_memory=True)
    memory.load_state_dict(baseline.state_dict(), strict=False)
    sample = observation_space().sample()
    observations = pack([sample], "cpu")
    previous = torch.zeros(1, 9)
    old = baseline(observations, previous, baseline.initial(1, "cpu"))
    new = memory(observations, previous, memory.initial(1, "cpu"))
    for a, b in zip(old[0], new[0]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.count_nonzero(new[2][:, 96:]) > 0
    path = tmp_path / "weights.pt"
    torch.save(dict(architecture=dict(recurrent=False, visit_memory=True),
                    model=memory.state_dict(), temperature=.75), path)
    monkeypatch.setattr(agent, "WEIGHTS", path)
    bot = agent.DoomAgent(observation_space(), action_space(), "cpu")
    assert action_space().contains(bot.act(sample))
    assert bot.hidden[0, -1] == 1
    bot.reset()
    assert not torch.count_nonzero(bot.hidden)


def test_revisit_window_keeps_progress_and_censors_trailing_events():
    cells = [(0, 0), (1, 0), (0, 0), (2, 0), (1, 0), (0, 0), (0, 0)]
    rows = [[0] * 12 + list(cell) for cell in cells]
    result = revisit_context(rows, window=2)
    assert result["eligible_revisits"] == 2
    assert result["immediate_returns"] == 1
    assert result["progress_within_window"] == 1
    assert result["no_progress_within_window"] == 1
