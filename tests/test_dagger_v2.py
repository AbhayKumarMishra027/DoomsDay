import numpy as np
from doom_env import observation_space

from training.imitation import encode_demos
from training.v2_scenarios import BASE_SEED, PUBLIC, plan_for
from training.v2_tournament import PROFILES, paired_intervals


def test_dagger_keeps_executed_action_history_separate_from_expert_labels():
    observations = [observation_space().sample() for _ in range(2)]
    actions = np.zeros((2,9),np.int8)
    actions[:,7] = 1
    executed_history = np.zeros_like(actions)
    executed_history[1,3] = 1
    encoded = encode_demos(observations, actions, [2,2], executed_history, include_pixels=False)
    np.testing.assert_array_equal(encoded[7],executed_history)
    assert encoded[8][1,4] == 1
    assert encoded[8][1,1] == 0
    assert encoded[6].shape == (2,1,1,4)


def test_splits_are_disjoint_and_low_resource_variants_have_no_ammo_pickup():
    assert set(PUBLIC["dev"]).isdisjoint(PUBLIC["test"]+PUBLIC["dagger"]+PUBLIC["combat"])
    assert set(PUBLIC["test"]).isdisjoint(PUBLIC["dagger"]+PUBLIC["combat"])
    assert len(set(BASE_SEED.values())) == len(BASE_SEED)
    plan = plan_for(BASE_SEED["combat"],0,"combat")
    assert 76 <= plan["height"] <= 100
    assert len([thing for thing in plan["things"] if thing[1] in (3001,3002,3004,9)]) >= 2
    assert not any(thing[1] == 2007 for thing in plan["things"])


def test_paired_intervals_keep_seeds_together_and_filter_public_maps():
    fields = ("exit", "survival", "kills", "damage", "coverage_128", "doors",
              "doors_traversed", "keys", "unlocks")
    base = [dict.fromkeys(fields, 0) | dict(task=task, wad=task, map="MAP01", tier=4,
             scores=dict.fromkeys(PROFILES, 0))
            for task in ("public", "public", "procedural", "procedural")]
    challenger = [row | {"survival": survival} for row,survival in zip(base,(0,1,1,1),strict=True)]
    public = paired_intervals(challenger, base, public_only=True)
    mixed = paired_intervals(challenger, base, public_only=False)
    assert public["survival"] == {"delta": .5, "ci95": [.5,.5]}
    assert mixed["survival"] == {"delta": .75, "ci95": [.5,1.]}
