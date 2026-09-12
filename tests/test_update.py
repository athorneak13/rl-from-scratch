"""Property tests for the Agent and the PPO update.

Safe to read — no implementation, only contracts. These check properties that
must hold for *any* correct PPO, not numbers copied from a reference.

Expects in ppo.py:
    Agent(envs)  with .get_value(x) and .get_action_and_value(x, action=None)
    ppo_update(agent, optimizer, batch, advantages, returns, **hparams)
        -> dict with at least pg_loss, v_loss, entropy, approx_kl, clipfrac

Run:  pytest tests/test_update.py -q
"""

import math

import pytest
import torch

from ppo import Agent, collect_rollout, compute_gae, make_envs, ppo_update

NUM_ENVS = 4
NUM_STEPS = 32


@pytest.fixture
def envs():
    e = make_envs(num_envs=NUM_ENVS, seed=0)
    yield e
    e.close()


@pytest.fixture
def agent(envs):
    torch.manual_seed(0)
    return Agent(envs)


@pytest.fixture
def rollout(envs, agent):
    batch = collect_rollout(envs, NUM_STEPS, agent=agent)
    adv, ret = compute_gae(
        batch["rewards"], batch["values"], batch["dones"],
        batch["next_value"], batch["next_done"], 0.99, 0.95,
    )
    return batch, adv, ret


# --- Agent contract -------------------------------------------------------

def test_shapes(agent, envs):
    x = torch.zeros((NUM_ENVS,) + envs.single_observation_space.shape)
    a, lp, ent, v = agent.get_action_and_value(x)
    assert a.shape == (NUM_ENVS,)
    assert lp.shape == (NUM_ENVS,)
    assert ent.shape == (NUM_ENVS,)
    assert v.shape == (NUM_ENVS, 1)
    assert agent.get_value(x).shape == (NUM_ENVS, 1)


def test_entropy_near_uniform_at_init(agent, envs):
    """An untrained policy over 2 actions should start near maximum entropy.

    Much below ln(2) at init means the logits aren't near-zero — usually a
    too-large init on the final actor layer.
    """
    x = torch.zeros((NUM_ENVS,) + envs.single_observation_space.shape)
    _, _, entropy, _ = agent.get_action_and_value(x)
    assert entropy.mean().item() == pytest.approx(math.log(2), abs=0.05)


def test_reevaluating_stored_action_reproduces_its_logprob(agent, envs):
    """The ratio-is-1 property, isolated.

    Passing a stored action back in must return the logprob of THAT action
    under the unchanged policy. If this fails, every ratio in your surrogate
    is wrong — most often because the action= branch re-samples instead of
    evaluating, or evaluates the sampled action rather than the given one.
    """
    torch.manual_seed(0)
    x = torch.randn((NUM_ENVS,) + envs.single_observation_space.shape)
    action, logprob, _, _ = agent.get_action_and_value(x)
    _, relogprob, _, _ = agent.get_action_and_value(x, action)
    assert torch.allclose(logprob, relogprob, atol=1e-6)
    ratio = (relogprob - logprob).exp()
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6)


def test_given_action_is_returned_unchanged(agent, envs):
    x = torch.randn((NUM_ENVS,) + envs.single_observation_space.shape)
    action = torch.zeros(NUM_ENVS, dtype=torch.long)
    out_action, _, _, _ = agent.get_action_and_value(x, action)
    assert torch.equal(out_action, action)


# --- Update contract ------------------------------------------------------

def _optimizer(agent):
    return torch.optim.Adam(agent.parameters(), lr=2.5e-4, eps=1e-5)


def test_returns_metrics(agent, rollout):
    batch, adv, ret = rollout
    out = ppo_update(agent, _optimizer(agent), batch, adv, ret)
    for key in ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"):
        assert key in out, f"missing metric {key!r}"
        assert math.isfinite(float(out[key])), f"{key} is not finite"


def test_update_changes_parameters(agent, rollout):
    batch, adv, ret = rollout
    before = [p.detach().clone() for p in agent.parameters()]
    ppo_update(agent, _optimizer(agent), batch, adv, ret)
    after = list(agent.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    assert all(torch.isfinite(a).all() for a in after)


def test_clipfrac_responds_to_clip_coef(agent, rollout):
    """clipfrac must measure the fraction of ratios the clip actually bit.

    With a huge clip_coef nothing can be clipped; with a tiny one, almost
    everything is (after the first minibatch moves the policy at all). A
    clipfrac that is always 0.0 usually means it's computed from the clipped
    ratio instead of the raw one.
    """
    batch, adv, ret = rollout
    state = {k: v.detach().clone() for k, v in agent.state_dict().items()}

    loose = ppo_update(agent, _optimizer(agent), batch, adv, ret, clip_coef=1e9)
    agent.load_state_dict(state)
    tight = ppo_update(agent, _optimizer(agent), batch, adv, ret, clip_coef=1e-8)

    assert float(loose["clipfrac"]) == pytest.approx(0.0, abs=1e-6)
    assert float(tight["clipfrac"]) > float(loose["clipfrac"])


def test_grad_norm_is_clipped(agent, rollout):
    """max_grad_norm must be applied to the grads actually used by step().

    Checked by observing the parameter delta: with a tiny max_grad_norm and a
    single full-batch step, Adam's update is bounded, so the policy cannot
    move far. A large delta means clip_grad_norm_ ran after step(), or not
    at all.
    """
    batch, adv, ret = rollout
    state = {k: v.detach().clone() for k, v in agent.state_dict().items()}

    ppo_update(agent, _optimizer(agent), batch, adv, ret,
               update_epochs=1, num_minibatches=1, max_grad_norm=1e-6)
    tiny = max((p - state[n]).abs().max().item()
               for n, p in agent.named_parameters())

    agent.load_state_dict(state)
    ppo_update(agent, _optimizer(agent), batch, adv, ret,
               update_epochs=1, num_minibatches=1, max_grad_norm=1e9)
    huge = max((p - state[n]).abs().max().item()
               for n, p in agent.named_parameters())

    assert tiny < huge, (
        f"max_grad_norm had no effect: delta {tiny:.3e} with clip 1e-6 vs "
        f"{huge:.3e} with clip 1e9"
    )


def test_approx_kl_is_nonnegative_and_small(agent, rollout):
    """approx_kl should be ~0 for one conservative pass, never negative.

    Persistently negative values point at a flipped logratio
    (old - new instead of new - old).
    """
    batch, adv, ret = rollout
    out = ppo_update(agent, _optimizer(agent), batch, adv, ret, update_epochs=1)
    kl = float(out["approx_kl"])
    assert kl >= -1e-6, f"approx_kl negative: {kl}"
    assert kl < 1.0, f"approx_kl implausibly large for one pass: {kl}"


def test_repeated_updates_reduce_value_error(agent, rollout):
    """Overfitting one batch must drive the critic toward its own returns.

    This is the end-to-end smoke test: if the value head can't fit 128 fixed
    targets in 30 passes, the value loss or the optimizer wiring is wrong.
    """
    batch, adv, ret = rollout
    opt = _optimizer(agent)
    flat_obs = batch["obs"].reshape((-1,) + batch["obs"].shape[2:])
    flat_ret = ret.reshape(-1)

    def value_err():
        with torch.no_grad():
            return (agent.get_value(flat_obs).flatten() - flat_ret).pow(2).mean().item()

    start = value_err()
    for _ in range(30):
        ppo_update(agent, opt, batch, adv, ret, ent_coef=0.0)
    assert value_err() < start
