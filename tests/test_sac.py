"""Property tests for SAC. Safe to read — contracts only, no implementation.

These check invariants that must hold for any correct SAC, not values copied
from a reference. Work them roughly in file order: everything before the
ReplayBuffer section needs only Actor and SoftQNetwork.

Run:  pytest tests/test_sac.py -q
"""

import math

import numpy as np
import pytest
import torch

from ppo import make_envs
from sac import Actor, ReplayBuffer, SoftQNetwork

ENV_ID = "Pendulum-v1"
N = 4


@pytest.fixture(scope="module")
def envs():
    e = make_envs(env_id=ENV_ID, num_envs=1, seed=0)
    yield e
    e.close()


@pytest.fixture
def actor(envs):
    torch.manual_seed(0)
    return Actor(envs)


@pytest.fixture
def obs(envs):
    torch.manual_seed(0)
    return torch.randn((N,) + envs.single_observation_space.shape)


# --- Actor ---------------------------------------------------------------

def test_shapes(actor, obs, envs):
    action, log_prob, mean_action = actor.get_action(obs)
    dim = int(np.prod(envs.single_action_space.shape))
    assert action.shape == (N, dim)
    assert log_prob.shape == (N, 1)
    assert mean_action.shape == (N, dim)


def test_actions_respect_bounds(actor, envs):
    """Tanh squashing plus rescaling must keep every action inside the box.

    Pendulum's range is [-2, 2], so an un-rescaled tanh output would sit in
    [-1, 1] and silently halve the usable torque rather than erroring.
    """
    torch.manual_seed(1)
    big = torch.randn((256,) + envs.single_observation_space.shape) * 50
    action, _, mean_action = actor.get_action(big)
    low = torch.as_tensor(envs.single_action_space.low, dtype=torch.float32)
    high = torch.as_tensor(envs.single_action_space.high, dtype=torch.float32)
    for name, a in (("sampled", action), ("mean", mean_action)):
        assert (a >= low).all() and (a <= high).all(), f"{name} action out of bounds"
    # And the bound should actually be approached, not just respected by a
    # policy whose outputs are all tiny.
    assert action.abs().max() > 0.5 * float(high.max())


def test_log_std_is_clamped(actor, envs):
    from sac import LOG_STD_MAX, LOG_STD_MIN

    torch.manual_seed(2)
    big = torch.randn((256,) + envs.single_observation_space.shape) * 50
    _, log_std = actor(big)
    assert log_std.min() >= LOG_STD_MIN - 1e-6
    assert log_std.max() <= LOG_STD_MAX + 1e-6


def test_log_prob_matches_empirical_density(actor, envs):
    """The tanh correction, checked numerically.

    log_prob must be the density of the SQUASHED action. Omitting the
    log(1 - tanh^2(u)) correction is the classic SAC bug: nothing errors, the
    entropy term is simply wrong and alpha drifts. Here we compare the reported
    log-prob against a histogram estimate of the sampled action density for a
    single fixed state.
    """
    torch.manual_seed(3)
    one = torch.zeros((1,) + envs.single_observation_space.shape)
    batch = one.repeat(60_000, 1)
    with torch.no_grad():
        actions, log_probs, _ = actor.get_action(batch)
    a = actions[:, 0].numpy()
    lp = log_probs[:, 0].numpy()

    lo, hi = np.percentile(a, [10, 90])
    hist, edges = np.histogram(a, bins=60, range=(lo, hi), density=True)
    # density=True normalises so the integral over (lo, hi) is 1, but that range
    # holds only ~80% of the mass, inflating the estimate by 1/0.8. Scale by the
    # in-range fraction to recover the true density, or the comparison carries a
    # systematic ~log(1.25) = 0.22 offset that eats most of the tolerance.
    in_range = float(((a >= lo) & (a <= hi)).mean())
    idx = np.clip(np.digitize(a, edges) - 1, 0, len(hist) - 1)
    inside = (a > lo) & (a < hi) & (hist[idx] > 0)

    empirical = np.log(hist[idx][inside] * in_range)
    reported = lp[inside]
    err = np.abs(empirical - reported).mean()
    assert err < 0.10, (
        f"mean |log_prob - log(empirical density)| = {err:.3f}; "
        "suggests the tanh change-of-variables correction is missing or wrong"
    )


def test_sampling_is_stochastic_but_mean_is_not(actor, obs):
    a1, _, m1 = actor.get_action(obs)
    a2, _, m2 = actor.get_action(obs)
    assert not torch.allclose(a1, a2), "sampled actions should differ between calls"
    assert torch.allclose(m1, m2), "the deterministic action should not"


# --- Critic --------------------------------------------------------------

def test_critic_shape_and_action_dependence(envs, obs):
    """Q must actually depend on the action — a critic that ignores `a` trains
    happily and teaches the actor nothing."""
    torch.manual_seed(4)
    qf = SoftQNetwork(envs)
    dim = int(np.prod(envs.single_action_space.shape))
    a1 = torch.zeros(N, dim)
    a2 = torch.ones(N, dim)
    q1, q2 = qf(obs, a1), qf(obs, a2)
    assert q1.shape == (N, 1)
    assert not torch.allclose(q1, q2), "Q(s,a) is independent of a"


def test_twin_critics_are_independent(envs, obs):
    torch.manual_seed(5)
    qf1 = SoftQNetwork(envs)
    torch.manual_seed(6)
    qf2 = SoftQNetwork(envs)
    dim = int(np.prod(envs.single_action_space.shape))
    a = torch.zeros(N, dim)
    assert not torch.allclose(qf1(obs, a), qf2(obs, a)), (
        "twin critics initialised identically; they must be independent or the "
        "min() over them does nothing"
    )


# --- Replay buffer -------------------------------------------------------

def _fill(buf, envs, n, terminated_at=()):
    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    for i in range(n):
        buf.add(
            np.full(obs_shape, i, dtype=np.float32),
            np.zeros(act_shape, dtype=np.float32),
            float(i),
            np.full(obs_shape, i + 1, dtype=np.float32),
            bool(i in terminated_at),
        )


def test_buffer_len_and_sample_shapes(envs):
    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    buf = ReplayBuffer(1000, obs_shape, act_shape)
    assert len(buf) == 0
    _fill(buf, envs, 100)
    assert len(buf) == 100
    o, a, r, no, d = buf.sample(32)
    assert o.shape == (32,) + obs_shape
    assert a.shape == (32,) + act_shape
    assert no.shape == (32,) + obs_shape
    assert r.shape in ((32,), (32, 1))
    assert d.shape in ((32,), (32, 1))


def test_buffer_evicts_oldest_when_full(envs):
    obs_shape = envs.single_observation_space.shape
    buf = ReplayBuffer(50, obs_shape, envs.single_action_space.shape)
    _fill(buf, envs, 120)
    assert len(buf) == 50, "capacity should cap length"
    o, _, _, _, _ = buf.sample(50)
    # values were written as the step index, so surviving ones must be recent
    assert o.min().item() >= 70 - 1e-6, "old transitions should have been evicted"


def test_buffer_transitions_stay_consistent(envs):
    """next_obs of a stored transition must be its own successor, not another
    episode's. Values are written so that next_obs == obs + 1."""
    obs_shape = envs.single_observation_space.shape
    buf = ReplayBuffer(500, obs_shape, envs.single_action_space.shape)
    _fill(buf, envs, 400)
    o, _, _, no, _ = buf.sample(128)
    o = torch.as_tensor(o, dtype=torch.float32)
    no = torch.as_tensor(no, dtype=torch.float32)
    assert torch.allclose(no, o + 1.0, atol=1e-5), (
        "sampled next_obs does not match the obs it was stored with"
    )


def test_buffer_preserves_termination_flags(envs):
    """terminated must round-trip. It is TERMINATION only, never
    terminated-or-truncated: Pendulum-v1 never terminates, so a buffer full of
    True here means truncation is being stored and bootstrapping will be cut
    at every time limit."""
    obs_shape = envs.single_observation_space.shape
    buf = ReplayBuffer(500, obs_shape, envs.single_action_space.shape)
    _fill(buf, envs, 200, terminated_at={7, 99, 150})
    _, _, _, _, d = buf.sample(200)
    d = torch.as_tensor(np.asarray(d)).float().reshape(-1)
    assert 0 < d.sum().item() <= 10, f"expected a handful of terminals, got {d.sum().item()}"
