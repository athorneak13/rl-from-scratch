"""Truncation bootstrapping in collect_rollout. Contracts only.

A time-limit cutoff is not a terminal state: the agent would have kept
collecting reward. With bootstrap_truncation=True the truncated step's reward
gets gamma * V(true final obs) added, and done stays 1 so GAE doesn't carry
across the reset. With it off, behaviour is unchanged.

CartPole with a 3-step time limit truncates every 3rd step; a short random-ish
policy can't tip the pole past 12 degrees that fast, so nothing terminates.

Run:  pytest tests/test_truncation.py -q
"""

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.vector import AutoresetMode

from ppo import Agent, collect_rollout

N, T, LIMIT, GAMMA = 2, 12, 3, 0.9


def short_envs(seed=0):
    """Same construction as ppo.make_envs, plus a short time limit."""
    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make("CartPole-v1", max_episode_steps=LIMIT) for _ in range(N)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs.reset(seed=seed)
    return envs


def rollout(bootstrap):
    """-> (rollout dict, [(final_obs, value)] for each bootstrap value call).

    Bootstrap calls are recognised as get_value on a batch of 1; acting uses
    get_action_and_value, and the end-of-rollout next_value is a batch of N.
    """
    torch.manual_seed(0)
    envs = short_envs()
    torch.manual_seed(1)
    agent = Agent(envs)
    calls = []
    orig = agent.get_value

    def recording(x):
        v = orig(x)
        if x.shape[0] == 1:
            calls.append((x.clone(), v.detach().clone()))
        return v

    agent.get_value = recording
    torch.manual_seed(2)
    out = collect_rollout(envs, T, agent=agent, gamma=GAMMA, bootstrap_truncation=bootstrap)
    envs.close()
    return out, calls


TRUNC_STEPS = [t for t in range(T) if (t + 1) % LIMIT == 0]


@pytest.fixture(scope="module")
def runs():
    return rollout(False), rollout(True)


def test_off_is_unchanged(runs):
    (_, calls_off), _ = runs
    assert calls_off == [], "bootstrap_truncation=False must not bootstrap"


def test_only_truncated_steps_change(runs):
    (off, _), (on, _) = runs
    diff = (on["rewards"] - off["rewards"]).abs()
    changed = sorted({int(t) for t in torch.nonzero(diff > 0)[:, 0]})
    assert changed == TRUNC_STEPS


def test_bonus_is_gamma_times_value_of_final_obs(runs):
    (off, _), (on, calls) = runs
    # Both envs truncate together, so calls come in (step, env) order.
    assert len(calls) == len(TRUNC_STEPS) * N
    k = 0
    for t in TRUNC_STEPS:
        for i in range(N):
            final_obs, v = calls[k]
            k += 1
            bonus = on["rewards"][t, i] - off["rewards"][t, i]
            assert torch.allclose(bonus, GAMMA * v.squeeze(), atol=1e-6)
            # It must be the TRUE final obs, not the reset obs that step()
            # returns on a done step under SAME_STEP autoreset.
            reset_obs = on["obs"][t + 1, i] if t + 1 < T else None
            if reset_obs is not None:
                assert not torch.allclose(final_obs.squeeze(0), reset_obs)


def test_done_still_set_after_truncation(runs):
    """The bootstrap goes into the reward; done must stay 1 so GAE doesn't also
    bootstrap from the next episode's first state."""
    _, (on, _) = runs
    for t in TRUNC_STEPS:
        if t + 1 < T:
            assert (on["dones"][t + 1] == 1).all()
