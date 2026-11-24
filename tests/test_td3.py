"""Property tests for TD3. Contracts only, no implementation.

Same approach as test_sac.py: invariants that must hold for any correct TD3,
not values copied from a reference.

Target smoothing and the soft update are tested through td3.target_action and
td3.soft_update; the delay is tested by counting soft_update calls in train().

Run:  pytest tests/test_td3.py -q
"""

import numpy as np
import pytest
import torch

import sac
import td3
from ppo import make_envs
from test_sac import _fill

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
    return td3.Actor(envs)


@pytest.fixture
def obs(envs):
    torch.manual_seed(0)
    return torch.randn((N,) + envs.single_observation_space.shape)


def _bounds(envs):
    low = torch.as_tensor(envs.single_action_space.low, dtype=torch.float32)
    high = torch.as_tensor(envs.single_action_space.high, dtype=torch.float32)
    return low, high


# --- Actor ---------------------------------------------------------------

def test_actor_shape(actor, obs, envs):
    dim = int(np.prod(envs.single_action_space.shape))
    assert actor(obs).shape == (N, dim)


def test_actor_is_deterministic(actor, obs):
    """mu(s) is a function, not a sample. Exploration noise is added outside the
    actor; noise inside it would also leak into the target policy."""
    assert torch.equal(actor(obs), actor(obs))


def test_actions_respect_bounds(actor, envs):
    """Same failure mode as SAC: an un-rescaled tanh keeps Pendulum's torque in
    [-1, 1], half the real range, and nothing errors."""
    torch.manual_seed(1)
    big = torch.randn((256,) + envs.single_observation_space.shape) * 50
    with torch.no_grad():
        a = actor(big)
    low, high = _bounds(envs)
    assert (a >= low).all() and (a <= high).all(), "action out of bounds"
    assert a.abs().max() > 0.5 * float(high.max()), "bounds never approached"


def test_action_bounds_move_with_the_module(actor):
    """action_scale/action_bias must be registered buffers so .to(device) moves
    them, and so a target actor built by load_state_dict carries them too."""
    names = dict(actor.named_buffers())
    assert "action_scale" in names and "action_bias" in names
    assert set(names) <= set(actor.state_dict())


# --- Critic --------------------------------------------------------------

def test_critic_shape_and_action_dependence(envs, obs):
    """A critic that ignores `a` trains happily and gives the actor a zero
    deterministic policy gradient."""
    torch.manual_seed(4)
    qf = td3.QNetwork(envs)
    dim = int(np.prod(envs.single_action_space.shape))
    q0, q1 = qf(obs, torch.zeros(N, dim)), qf(obs, torch.ones(N, dim))
    assert q0.shape == (N, 1)
    assert not torch.allclose(q0, q1), "Q(s,a) is independent of a"


def test_twin_critics_are_independent(envs, obs):
    torch.manual_seed(5)
    qf1 = td3.QNetwork(envs)
    torch.manual_seed(6)
    qf2 = td3.QNetwork(envs)
    dim = int(np.prod(envs.single_action_space.shape))
    a = torch.zeros(N, dim)
    assert not torch.allclose(qf1(obs, a), qf2(obs, a)), (
        "twin critics initialised identically; the min() over them does nothing"
    )


def test_actor_gradient_reaches_actor_through_critic(actor, envs, obs):
    """The deterministic policy gradient: -Q1(s, mu(s)) must backprop through the
    critic into the actor. A detach or no_grad on mu(s) silently zeroes it."""
    torch.manual_seed(7)
    qf = td3.QNetwork(envs)
    loss = -qf(obs, actor(obs)).mean()
    loss.backward()
    grads = [p.grad for p in actor.parameters()]
    assert all(g is not None for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0


# --- Target policy smoothing ---------------------------------------------

def test_smoothing_noise_is_clipped(actor, envs):
    """|a~ - mu'(s')| <= noise_clip * action_scale, however large the noise std.
    Without the clip, a huge policy_noise turns the target into random actions."""
    torch.manual_seed(8)
    x = torch.randn((2048,) + envs.single_observation_space.shape)
    with torch.no_grad():
        mu = actor(x)
    a = td3.target_action(actor, x, policy_noise=100.0, noise_clip=0.1)
    bound = 0.1 * actor.action_scale
    assert ((a - mu).abs() <= bound + 1e-6).all(), "smoothing noise not clipped"
    assert ((a - mu).abs() > 0.9 * bound).any(), "noise never reaches the clip"


def test_smoothed_action_stays_in_bounds(actor, envs):
    """Noise added near a bound must be clamped back into the action space."""
    torch.manual_seed(9)
    x = torch.randn((2048,) + envs.single_observation_space.shape) * 50
    a = td3.target_action(actor, x, policy_noise=100.0, noise_clip=10.0)
    low, high = _bounds(envs)
    assert (a >= low - 1e-6).all() and (a <= high + 1e-6).all()


def test_smoothing_scales_with_action_range(actor, obs):
    """Noise is in units of action_scale, as in the paper ([-1, 1] actions)."""
    torch.manual_seed(10)
    x = obs.repeat(4096, 1)
    with torch.no_grad():
        mu = actor(x)
    a = td3.target_action(actor, x, policy_noise=0.01, noise_clip=10.0)
    std = (a - mu).std().item()
    expected = 0.01 * float(actor.action_scale.max())
    assert abs(std - expected) < 0.1 * expected, f"noise std {std:.4f}, expected {expected:.4f}"


def test_target_action_has_no_gradient(actor, obs):
    """The target y is a fixed regression target; no graph may reach the
    target actor."""
    assert not td3.target_action(actor, obs, 0.2, 0.5).requires_grad


# --- Soft target updates -------------------------------------------------

def _pair(envs):
    torch.manual_seed(11)
    net = td3.QNetwork(envs)
    torch.manual_seed(12)
    target = td3.QNetwork(envs)
    return net, target


@pytest.mark.parametrize("tau", [0.0, 0.5, 1.0])
def test_soft_update_is_polyak_average(envs, tau):
    net, target = _pair(envs)
    before = [p.detach().clone() for p in target.parameters()]
    td3.soft_update(net, target, tau)
    for p, t, b in zip(net.parameters(), target.parameters(), before):
        assert torch.allclose(t, tau * p + (1 - tau) * b, atol=1e-6)


def test_soft_update_leaves_online_net_alone(envs):
    net, target = _pair(envs)
    before = [p.detach().clone() for p in net.parameters()]
    td3.soft_update(net, target, 0.3)
    assert all(torch.equal(p, b) for p, b in zip(net.parameters(), before))


_REAL_SOFT_UPDATE = td3.soft_update


def _count_soft_updates(monkeypatch, policy_frequency):
    calls = []
    monkeypatch.setattr(td3, "soft_update",
                        lambda n, t, tau: (calls.append(t), _REAL_SOFT_UPDATE(n, t, tau)))
    td3.train(total_timesteps=600, learning_starts=200, batch_size=32, buffer_size=1_000,
              policy_frequency=policy_frequency)
    return calls


def test_targets_update_only_on_delayed_steps(monkeypatch):
    """TD3's third trick: actor AND all three targets update once per
    policy_frequency critic updates, not every step. Critic updates run at
    steps 201..599 here (399 of them); with d=2 the delayed block runs on the
    199 even ones, and each run updates 3 targets."""
    critic_steps = range(201, 600)
    for d in (1, 2, 4):
        calls = _count_soft_updates(monkeypatch, d)
        delayed = sum(1 for s in critic_steps if s % d == 0)
        assert len(calls) == 3 * delayed, f"policy_frequency={d}: {len(calls)} target updates"
        kinds = {type(t).__name__ for t in calls}
        assert kinds == {"Actor", "QNetwork"} and len({id(t) for t in calls}) == 3, (
            "expected both target critics and the target actor"
        )


# --- Replay buffer -------------------------------------------------------

def test_buffer_copy_matches_sac(envs):
    """td3.ReplayBuffer is a deliberate copy of sac.ReplayBuffer. test_sac.py
    covers the contract; this catches the copies drifting apart. Same data and
    same numpy seed must give identical samples."""
    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    bufs, samples = [], []
    for mod in (sac, td3):
        buf = mod.ReplayBuffer(300, obs_shape, act_shape)
        _fill(buf, envs, 500, terminated_at={10, 420})
        np.random.seed(0)
        bufs.append(buf)
        samples.append(buf.sample(64))
    for a, b in zip(*samples):
        assert torch.equal(a, b)
    # A sample can miss a rare row (here, the one surviving terminal), so also
    # compare everything stored.
    for name in ("obs", "actions", "rewards", "next_obs", "terminated"):
        assert np.array_equal(getattr(bufs[0], name), getattr(bufs[1], name)), name


# --- Training loop -------------------------------------------------------

def test_train_smoke():
    """Runs past learning_starts through critic, actor and target updates and
    returns the (actor, final_return) contract."""
    actor, final = td3.train(
        total_timesteps=600, learning_starts=200, batch_size=32, buffer_size=1_000,
    )
    assert isinstance(actor, td3.Actor)
    assert np.isfinite(final)
