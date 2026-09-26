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
from torch.distributions.normal import Normal
import torch.nn.functional as F
from collections import deque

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
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.terminated = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.capacity = capacity
        self.size = 0
        self.device = device

    def add(self, obs, action, reward, next_obs, terminated):
        """One transition per env. Shapes are per-env, unbatched over time."""
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = terminated
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)



    def sample(self, batch_size):
        """-> (obs, actions, rewards, next_obs, terminated), each (batch_size, ...)"""
        idx = np.random.randint(0, self.size, size=batch_size)

        return tuple(
            torch.as_tensor(arr[idx], device=self.device)
            for arr in (self.obs, self.actions, self.rewards, self.next_obs, self.terminated)
        )


    def __len__(self):
        return self.size
        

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

        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        action_dim = int(np.prod(envs.single_action_space.shape))
        low  = envs.single_action_space.low 
        high = envs.single_action_space.high
        self.register_buffer("action_scale", torch.tensor((high - low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias",  torch.tensor((high + low) / 2.0, dtype=torch.float32))


        self.actor_base = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256), 
            nn.ReLU()
        )
        self.actor_fc_mean = nn.Linear(256, action_dim)
        self.actor_fc_logstd = nn.Linear(256, action_dim)


        
    

    def forward(self, x):
        """x (N, *obs_shape) -> (mean, log_std), each (N, action_dim).

        log_std should be clamped to [LOG_STD_MIN, LOG_STD_MAX].
        """
        x = self.actor_base(x)
        mu = self.actor_fc_mean(x)
        log_std = self.actor_fc_logstd(x)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)


        return mu, log_std

    def get_action(self, x):
        """x (N, *obs_shape) -> (action, log_prob, mean_action)

        Shapes: action (N, action_dim), log_prob (N, 1), mean_action (N, action_dim)
        """

        mu, log_std = self(x)

        dist = Normal(mu, log_std.exp())

        u = dist.rsample()

        action = torch.tanh(u) * self.action_scale + self.action_bias

        mean_action = torch.tanh(mu) * self.action_scale + self.action_bias

        log_prob = dist.log_prob(u) - torch.log(1 - torch.tanh(u)**2 + 1e-6) - torch.log(self.action_scale)
        log_prob = log_prob.sum(-1, keepdim=True)



        return action, log_prob, mean_action


class SoftQNetwork(nn.Module):
    """Q(s, a). Two independent instances form the twin critics."""

    def __init__(self, envs):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        action_dim = int(np.prod(envs.single_action_space.shape))
        self.critic = nn.Sequential(
                    nn.Linear(obs_dim+action_dim, 256),
                    nn.ReLU(),
                    nn.Linear(256, 256), 
                    nn.ReLU(),
                    nn.Linear(256, 1)
                )


    def forward(self, x, a):
        """x (N, *obs_shape), a (N, action_dim) -> q (N, 1)"""
        x = torch.cat([x, a], dim=-1)
        x = self.critic(x)
        return x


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

    if logger is None: logger = lambda _: None

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)   # before constructing anything
    envs      = make_envs(env_id=env_id, num_envs=1, seed=seed)
    envs.action_space.seed(seed)      # separate RNG — warmup actions are unseeded without this
    actor     = Actor(envs).to(device)
    qf1, qf2  = SoftQNetwork(envs).to(device), SoftQNetwork(envs).to(device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=policy_lr)
    q_optimizer = torch.optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=q_lr)


    qf1_target, qf2_target = SoftQNetwork(envs).to(device), SoftQNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    
    action_dim = int(np.prod(envs.single_action_space.shape))
    obs_shape= envs.single_observation_space.shape
    action_shape = envs.single_action_space.shape
    replay_buffer = ReplayBuffer(buffer_size, obs_shape, action_shape, device)

    if autotune:
        target_entropy = -float(action_dim)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = torch.optim.Adam([log_alpha], lr=q_lr)
    else:
        alpha = 0.2


    recent_returns = deque(maxlen=100)
    start_time = time.time()
    obs, _ = envs.reset(seed=seed)

    for global_step in range(total_timesteps):

        if global_step < learning_starts:
            action = envs.action_space.sample()
        else:
            with torch.no_grad():
                action, _, _ = actor.get_action(torch.as_tensor(obs, dtype=torch.float32, device=device))
                action = action.cpu().numpy()

        next_obs, reward, term, trunc, info = envs.step(action)

        if "episode" in info:
            for r in info["episode"]["r"][info["_episode"]].tolist():
                recent_returns.append(r)
                logger({"charts/episodic_return": r, "global_step": global_step})

        real_next_obs = next_obs.copy()
        done = np.logical_or(term, trunc)

        if done.any():
            for i in np.where(done)[0]:
                real_next_obs[i] = info["final_obs"][i]

        replay_buffer.add(obs[0], action[0], reward[0], real_next_obs[0], term[0])

        obs = next_obs

        if global_step > learning_starts:
            if global_step % train_freq == 0:
                for _ in range(gradient_steps):
                    obs_batch, actions_batch, rewards_batch, next_obs_batch, terminated_batch = replay_buffer.sample(batch_size)
                    #critic update
                    with torch.no_grad():
                        a2, logp2, _ = actor.get_action(next_obs_batch)
                        q1_target = qf1_target(next_obs_batch, a2)
                        q2_target = qf2_target(next_obs_batch, a2)
                        q_t = torch.min(q1_target, q2_target) - alpha * logp2
                        y = rewards_batch + gamma * (1 - terminated_batch) * q_t

                    q1 = qf1(obs_batch, actions_batch)
                    q2 = qf2(obs_batch, actions_batch)

                    critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    q_optimizer.zero_grad()
                    critic_loss.backward()
                    q_optimizer.step()

                    if global_step % policy_frequency == 0:
                        #actor update, alpha update
                        a_new, logp, _ = actor.get_action(obs_batch)
                        q1_pi = qf1(obs_batch, a_new)
                        q2_pi = qf2(obs_batch, a_new)
                        actor_loss = (alpha * logp - torch.min(q1_pi, q2_pi)).mean()
                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()

                        if autotune:
                            alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
                            a_optimizer.zero_grad()
                            alpha_loss.backward()
                            a_optimizer.step()
                            alpha = log_alpha.exp().item()

            
            if global_step % target_network_frequency == 0:
                #soft update of both targets
                with torch.no_grad():
                    for p, p_targ in zip(qf1.parameters(), qf1_target.parameters()):
                        p_targ.data.copy_(tau * p.data + (1 - tau) * p_targ.data)
                    for p, p_targ in zip(qf2.parameters(), qf2_target.parameters()):
                        p_targ.data.copy_(tau * p.data + (1 - tau) * p_targ.data)


            if global_step % 100 == 0:
                metrics = {
                    "losses/qf_loss": critic_loss.item(),
                    "losses/alpha": alpha,
                    "charts/SPS": int(global_step / (time.time() - start_time)),
                    "global_step": global_step,
                }
                if global_step % policy_frequency == 0:
                    metrics["losses/actor_loss"] = actor_loss.item()
                    if autotune:
                        metrics["losses/alpha_loss"] = alpha_loss.item()
                logger(metrics)

    final = float(np.mean(recent_returns)) if recent_returns else 0.0
    return actor, final






    





if __name__ == "__main__":
    actor, final = train()
    print("final rolling mean:", final)
