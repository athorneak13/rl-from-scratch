"""TD3 — Fujimoto et al. 2018 (1802.09477): deterministic actor, clipped double-Q,
target policy smoothing, delayed policy and target updates.

Standalone, like ppo.py and sac.py. The only thing imported from ppo.py is
make_envs, which is algorithm-agnostic and sets the autoreset mode that the
final_obs handling below depends on.

Logging follows the same contract as sac.py — a `logger` callable is injected and
this module never imports wandb, so it runs and tests offline.
"""

import random
import time

import numpy as np
import torch
from torch import nn

from ppo import make_envs
import torch.nn.functional as F
from collections import deque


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
    """Deterministic policy mu(s).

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


        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256), 
            nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()

        )

    def forward(self, x):
        """x (N, *obs_shape) -> action (N, action_dim), inside the action bounds."""
        x = self.actor_net(x)
        return x * self.action_scale + self.action_bias


class QNetwork(nn.Module):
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


def target_action(target_actor, next_obs, policy_noise, noise_clip):
    with torch.no_grad():
        a2 = target_actor(next_obs)
        a2_noise = torch.clip(torch.randn_like(a2)*policy_noise*target_actor.action_scale, -noise_clip*target_actor.action_scale, noise_clip*target_actor.action_scale)
        a2 = torch.clip(a2 + a2_noise, target_actor.action_bias - target_actor.action_scale, target_actor.action_bias + target_actor.action_scale)
        return a2

def soft_update(net, target_net, tau):
    #polyak average: target <- tau * net + (1 - tau) * target, in place
    with torch.no_grad():
        for p, p_targ in zip(net.parameters(), target_net.parameters()):
            p_targ.data.copy_(tau * p.data + (1 - tau) * p_targ.data)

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
    exploration_noise=0.1,
    policy_noise=0.2,
    noise_clip=0.5,
    pretanh_penalty=0.0,
    device="cpu",
    
):
    """Train TD3 to a fixed step budget. No early stopping.

    Args:
        logger: callable taking a metrics dict; None means no logging. Every
                call must include "global_step".
        policy_frequency:  critic updates per actor + target update (the delay d).
        exploration_noise: std of the Gaussian added to mu(s) when acting.
        policy_noise:      std of the target policy smoothing noise.
        noise_clip:        smoothing noise is clipped to [-noise_clip, noise_clip].
        All three are in units of action_scale, as in the paper, which assumes
        actions in [-1, 1]; on Pendulum ([-2, 2]) the absolute values double.

    Metrics to log, matching sac.py where the concept is shared:
        charts/episodic_return   charts/SPS
        losses/qf_loss           losses/actor_loss

    Returns:
        (actor, rolling_mean_return_over_last_100_episodes)
    """

    if logger is None: logger = lambda _: None

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)   # before constructing anything
    envs      = make_envs(env_id=env_id, num_envs=1, seed=seed)
    envs.action_space.seed(seed)      # separate RNG — warmup actions are unseeded without this
    low  = torch.tensor(envs.single_action_space.low, device=device, dtype=torch.float32)
    high = torch.tensor(envs.single_action_space.high, device=device, dtype=torch.float32)
    

    
    actor = Actor(envs).to(device)
    target_actor = Actor(envs).to(device)
    target_actor.load_state_dict(actor.state_dict())

    critic1, critic2 = QNetwork(envs).to(device), QNetwork(envs).to(device)

    target_critic1, target_critic2 = QNetwork(envs).to(device), QNetwork(envs).to(device)
    target_critic1.load_state_dict(critic1.state_dict())
    target_critic2.load_state_dict(critic2.state_dict())

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=policy_lr)

    critic_optimizer = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=q_lr)



    obs_shape= envs.single_observation_space.shape
    action_shape = envs.single_action_space.shape
    replay_buffer = ReplayBuffer(buffer_size, obs_shape, action_shape, device)

    recent_returns = deque(maxlen=100)
    start_time = time.time()
    obs, _ = envs.reset(seed=seed)

    for global_step in range(total_timesteps):

        if global_step < learning_starts:
            action = envs.action_space.sample()
        else:
            with torch.no_grad():
                action_no_noise = actor(torch.as_tensor(obs, dtype=torch.float32, device=device))
                action = torch.clamp(action_no_noise + torch.randn_like(action_no_noise)*exploration_noise*actor.action_scale, low, high).cpu().numpy()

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

                    with torch.no_grad():
                        a2 = target_action(target_actor, next_obs_batch, policy_noise, noise_clip)
                        target_q1 = target_critic1(next_obs_batch, a2)
                        target_q2 = target_critic2(next_obs_batch, a2)
                        y = rewards_batch + gamma * (1 - terminated_batch) * torch.min(target_q1, target_q2)

                    # critic update
                    q1 = critic1(obs_batch, actions_batch)
                    q2 = critic2(obs_batch, actions_batch)

                    critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    critic_optimizer.zero_grad()
                    critic_loss.backward()
                    critic_optimizer.step()

                    
                    if global_step % policy_frequency == 0:
                        pg_action_batch = actor(obs_batch)
                        pre = actor.actor_net[:-1](obs_batch)
                        pg_loss = -1.0 * critic1(obs_batch, pg_action_batch).mean() + pretanh_penalty * pre.pow(2).mean()

                        actor_optimizer.zero_grad()
                        pg_loss.backward()
                        actor_optimizer.step()

            
                        #soft update of all three targets
                        soft_update(critic1, target_critic1, tau)
                        soft_update(critic2, target_critic2, tau)
                        soft_update(actor, target_actor, tau)

            if global_step % 100 == 0:
                metrics = {
                    "losses/qf_loss": critic_loss.item(),
                    "charts/SPS": int(global_step / (time.time() - start_time)),
                    "global_step": global_step,
                }
                if global_step % policy_frequency == 0:
                    metrics["losses/actor_loss"] = pg_loss.item()
                logger(metrics)

    final = float(np.mean(recent_returns)) if recent_returns else 0.0
    return actor, final


if __name__ == "__main__":
    actor, final = train()
    print("final rolling mean:", final)
