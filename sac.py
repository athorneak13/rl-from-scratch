"""SAC — Haarnoja et al. 2018 (1812.05905): learned temperature, no V network.

Standalone, like ppo.py. The only things imported from ppo.py are the two pieces
that are genuinely algorithm-agnostic: layer_init and make_envs.

Logging follows the same contract as ppo.py — a `logger` callable is injected and
this module never imports wandb, so it runs and tests offline.
"""

import random
import time

import numpy as np
import torch
from torch import nn

from ppo import layer_init, make_envs

LOG_STD_MIN = -5
LOG_STD_MAX = 2


class ReplayBuffer:
    """Uniform replay over (obs, action, reward, next_obs, terminated).

    Two contract points that are easy to get wrong and fail silently:

    1. `terminated` is TERMINATION ONLY, never `terminated or truncated`.
       Bootstrapping must continue through time-limit truncation. Pendulum-v1
       only ever truncates and never terminates, so conflating them makes it
       unlearnable while raising no error anywhere.

    2. `next_obs` must be the TRUE next observation. Under
       AutoresetMode.SAME_STEP (what make_envs sets), the obs returned by
       envs.step() on a done step is already the reset obs; the real one is in
       info["final_obs"][i]. Storing the returned obs fills the buffer with
       transitions that jump between episodes.
    """

    def __init__(self, capacity, obs_shape, action_shape, device="cpu"):
        raise NotImplementedError

    def add(self, obs, action, reward, next_obs, terminated):
        """One transition per env. Shapes are per-env, unbatched over time."""
        raise NotImplementedError

    def sample(self, batch_size):
        """-> (obs, actions, rewards, next_obs, terminated), each (batch_size, ...)"""
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class Actor(nn.Module):
    """Tanh-squashed Gaussian policy.

    get_action returns a sample, its log-prob, and the deterministic action.
    The log-prob needs the change-of-variables correction for the tanh; without
    it the entropy term is wrong and alpha will not converge.

    Action bounds come off envs.single_action_space (low/high); the squashed
    output has to be rescaled into that range.
    """

    def __init__(self, envs):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """x (N, *obs_shape) -> (mean, log_std), each (N, action_dim).

        log_std should be clamped to [LOG_STD_MIN, LOG_STD_MAX].
        """
        raise NotImplementedError

    def get_action(self, x):
        """x (N, *obs_shape) -> (action, log_prob, mean_action)

        Shapes: action (N, action_dim), log_prob (N, 1), mean_action (N, action_dim)
        """
        raise NotImplementedError


class SoftQNetwork(nn.Module):
    """Q(s, a). Two independent instances form the twin critics."""

    def __init__(self, envs):
        super().__init__()
        raise NotImplementedError

    def forward(self, x, a):
        """x (N, *obs_shape), a (N, action_dim) -> q (N, 1)"""
        raise NotImplementedError


def train(
    env_id="Pendulum-v1",
    seed=1,
    total_timesteps=20_000,
    logger=None,
    buffer_size=1_000_000,
    batch_size=256,
    learning_starts=10_000,
    q_lr=1e-3,
    policy_lr=1e-3,
    gamma=0.99,
    tau=0.005,
    train_freq=1,
    gradient_steps=1,
    policy_frequency=2,
    target_network_frequency=1,
    autotune=True,
    device="cpu",
):
    """Train SAC to a fixed step budget. No early stopping.

    Args:
        logger: callable taking a metrics dict; None means no logging. Every
                call must include "global_step".
        autotune: learn alpha against target entropy -dim(A).

    Metrics to log, matching the CleanRL names the plotting scripts expect:
        charts/episodic_return   charts/SPS
        losses/qf1_loss          losses/qf2_loss
        losses/qf_loss           losses/actor_loss
        losses/alpha             losses/alpha_loss

    Returns:
        (actor, rolling_mean_return_over_last_100_episodes)
    """
    raise NotImplementedError


if __name__ == "__main__":
    actor, final = train()
    print("final rolling mean:", final)
