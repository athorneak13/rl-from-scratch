"""
Acceptance test for a from-scratch GAE implementation.

Safe to read — contains no GAE implementation, only the contract.

Expects ppo.py in the repo root to expose:

    def compute_gae(rewards, values, dones, next_value, next_done,
                    gamma, gae_lambda) -> (advantages, returns)

Array conventions (these are CleanRL's; the off-by-one on `dones` is the
part worth getting right before you start):

    rewards      (T, N)  reward received after acting in obs[t]
    values       (T, N)  V(obs[t]), computed before stepping
    dones        (T, N)  1.0 if obs[t] is the FIRST state of a new episode.
                         The boundary sits BEFORE rewards[t], not after.
    next_value   (N,)    V(obs[T]) -- bootstrap for the tail
    next_done    (N,)    done flag for obs[T]

    returns = advantages + values

Run:  pytest tests/test_gae.py -q
"""

import pathlib

import numpy as np
import pytest

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "traj.npz"
ATOL = 1e-5


@pytest.fixture(scope="module")
def traj():
    if not FIXTURE.exists():
        pytest.fail(f"fixture not found at {FIXTURE}")
    return np.load(FIXTURE, allow_pickle=False)


def _call(traj):
    from ppo import compute_gae

    return compute_gae(
        traj["rewards"],
        traj["values"],
        traj["dones"],
        traj["next_value"],
        traj["next_done"],
        float(traj["gamma"]),
        float(traj["gae_lambda"]),
    )


def test_shapes(traj):
    adv, ret = _call(traj)
    assert np.asarray(adv).shape == traj["rewards"].shape
    assert np.asarray(ret).shape == traj["rewards"].shape


def test_advantages_match(traj):
    adv, _ = _call(traj)
    adv = np.asarray(adv, dtype=np.float64)
    ref = traj["advantages"].astype(np.float64)
    max_err = np.abs(adv - ref).max()
    if max_err >= ATOL:
        t, n = np.unravel_index(np.abs(adv - ref).argmax(), ref.shape)
        pytest.fail(
            f"max abs err {max_err:.3e} >= {ATOL:g}\n"
            f"worst at t={t} env={n}: got {adv[t, n]:.6f} want {ref[t, n]:.6f}\n"
            f"dones near there: {traj['dones'][max(0, t - 1):t + 3, n]}"
        )


def test_returns_match(traj):
    _, ret = _call(traj)
    ret = np.asarray(ret, dtype=np.float64)
    ref = traj["returns"].astype(np.float64)
    assert np.abs(ret - ref).max() < ATOL


def test_terminal_boundaries_block_bootstrapping(traj):
    """A done at t+1 must cut the recurrence: advantage[t] collapses to delta[t]
    with no value bootstrap. Catches the classic sign/offset error on dones."""
    adv, _ = _call(traj)
    adv = np.asarray(adv, dtype=np.float64)
    rewards = traj["rewards"].astype(np.float64)
    values = traj["values"].astype(np.float64)
    dones = traj["dones"].astype(np.float64)

    T = rewards.shape[0]
    hits = [(t, n) for t in range(T - 1) for n in range(rewards.shape[1])
            if dones[t + 1, n] == 1.0]
    assert hits, "fixture has no interior episode boundaries"
    for t, n in hits:
        assert np.isclose(adv[t, n], rewards[t, n] - values[t, n], atol=ATOL), (
            f"at t={t} env={n}: episode ended, so advantage should equal "
            f"reward - value = {rewards[t, n] - values[t, n]:.6f}, "
            f"got {adv[t, n]:.6f}"
        )
