

"""PPO from scratch."""

import numpy as np
import torch
from torch import nn
from torch.distributions.categorical import Categorical
import random


def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    """Generalized advantage estimation.

    Args:
        rewards:    (T, N)
        values:     (T, N)
        dones:      (T, N)
        next_value: (N,)
        next_done:  (N,)
        gamma:      float
        gae_lambda: float

    Returns:
        (advantages, returns), each (T, N)
    """

    T, N = rewards.shape
    rewards, values, dones, next_value, next_done = (
        torch.as_tensor(x, dtype=torch.float32)
        for x in (rewards, values, dones, next_value, next_done)
    )
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        if t == T-1:
            v_next = next_value #(shape (N,))
            nonterminal = 1.0 - next_done #(shape (N,))
        else:
            v_next = values[t+1] #(shape (N,))
            nonterminal = 1.0 - dones[t+1] #(shape (N,))

        delta = rewards[t] + gamma * v_next*nonterminal - values[t] #δ_t = r_t + γV(s_{t+1}) − V(s_t), shape (N,)
        advantages[t] = delta + (gae_lambda * gamma) * nonterminal * last_advantage #A_t = δ_t + γλ · A_{t+1}
        last_advantage = advantages[t]

    returns = advantages + values

    return (advantages, returns)


def make_envs(env_id="CartPole-v1", num_envs=4, seed=1):
    """Vectorized envs. Boilerplate — nothing PPO-specific here."""
    import gymnasium as gym
    from gymnasium.vector import AutoresetMode

    def thunk():
        return gym.make(env_id)

    envs = gym.vector.SyncVectorEnv(
        [thunk for _ in range(num_envs)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    envs.reset(seed=seed)
    return envs


def collect_rollout(envs, num_steps, agent=None, device="cpu", next_obs=None, next_done=None):
    """Run the env loop and fill the rollout buffers.

    Args:
        envs:      vector env of N envs
        num_steps: T
        agent:     something that maps obs -> (action, logprob, value);
                   None means sample randomly with value 0

    Returns:
        dict with keys matching compute_gae's inputs:
            obs        (T, N, *obs_shape)
            actions    (T, N)
            logprobs   (T, N)
            rewards    (T, N)
            dones      (T, N)
            values     (T, N)
            next_value (N,)
            next_done  (N,)
    """

    N = envs.num_envs
    obs_shape = envs.single_observation_space.shape
    obs = torch.zeros((num_steps, N) + obs_shape, device=device)
    actions = torch.zeros((num_steps, N), dtype=torch.long, device=device)
    logprobs = torch.zeros((num_steps, N), device=device)
    rewards = torch.zeros((num_steps, N), device=device)
    dones = torch.zeros((num_steps, N), device=device)
    values = torch.zeros((num_steps, N), device=device)


    if next_obs is None:
        next_obs, _ = envs.reset()
        next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        next_done = torch.zeros(N, device=device)

     
    episode_returns = []  

    for t in range(num_steps):

        obs[t] = next_obs
        dones[t] = next_done

        if agent is None:
            action = torch.as_tensor(envs.action_space.sample(), device=device)
            logprob = torch.zeros(N, device=device)
            value = torch.zeros(N, device=device)
        else:
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)

        actions[t] = action
        logprobs[t] = logprob
        values[t] = value.flatten()

        next_obs, reward, term, trunc, info = envs.step(action.cpu().numpy())
        if "episode" in info:
            mask = info["_episode"]
            episode_returns += info["episode"]["r"][mask].tolist()
        
        rewards[t] = torch.as_tensor(reward, dtype=torch.float32, device=device)
        next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        next_done = torch.as_tensor(np.logical_or(term, trunc), dtype=torch.float32, device=device)

    if agent is None:
        next_value = torch.zeros(N, device=device)
    else:
        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()

    return {
        "obs": obs,
        "actions": actions,
        "logprobs": logprobs,
        "rewards": rewards,
        "dones": dones,
        "values": values,
        "next_value": next_value,
        "next_done": next_done,
        "episode_returns": episode_returns,
        "next_obs": next_obs
    }

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class Agent(torch.nn.Module):
    """Actor-critic for a discrete action space.

    obs/action dims come off the env:
        envs.single_observation_space.shape
        envs.single_action_space.n
    """

    def __init__(self, envs):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        n_actions = envs.single_action_space.n

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0)
        )

        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, n_actions), std=0.01)
        )

    

    def get_value(self, x):
        """x (N, *obs_shape) -> value (N, 1)"""
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        """x (N, *obs_shape) -> (action, logprob, entropy, value)

        action=None: sample a fresh action (rollout).
        action given: evaluate THAT action under the current policy (update).

        Shapes: action (N,), logprob (N,), entropy (N,), value (N, 1)
        """
        value = self.critic(x)
        actor_logits = self.actor(x)

        probs = Categorical(logits=actor_logits)
        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), value



def ppo_update(
    agent,
    optimizer,
    batch,
    advantages,
    returns,
    clip_coef=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    update_epochs=4,
    num_minibatches=4,
):
    """Run the PPO update on one rollout.

    Args:
        batch:      the dict from collect_rollout
        advantages: (T, N)
        returns:    (T, N)

    Returns:
        dict of metrics for logging, at least:
            pg_loss, v_loss, entropy, approx_kl, clipfrac
    """
    b_obs = batch["obs"].flatten(0, 1) #combine T, N
    b_logprobs = batch["logprobs"].reshape(-1)
    b_actions = batch["actions"].reshape(-1)
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)
    

    batch_size = b_obs.shape[0]
    minibatch_size = batch_size // num_minibatches
    inds = np.arange(batch_size)
    metrics = {k: [] for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac")}

    for epoch in range(update_epochs):
        np.random.shuffle(inds)
        for start in range(0, batch_size, minibatch_size):
            mb_inds = inds[start:start + minibatch_size]
            _, new_logprobs, new_entropy, new_value = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
            v_loss = 0.5 * ((new_value.flatten() - b_returns[mb_inds])**2).mean()
            logratio = new_logprobs - b_logprobs[mb_inds]
            ratio = logratio.exp()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()

            mb_advantages = b_advantages[mb_inds]
            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1-clip_coef, 1+clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()
            entropy_loss = new_entropy.mean()
            metrics["pg_loss"].append(pg_loss.item())
            metrics["v_loss"].append(v_loss.item())
            metrics["entropy"].append(entropy_loss.item())
            metrics["approx_kl"].append(approx_kl.item())
            metrics["clipfrac"].append(clipfrac.item())
            loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            optimizer.step()
            
    return {k: float(np.mean(v)) for k, v in metrics.items()}



def train(seed=1, total_timesteps=500_000, target_return=475.0):
    """Train until the mean return over the last 100 episodes hits target_return.

    Returns:
        (agent, rolling_mean_at_stop)
    """

    from collections import deque
    recent_returns = deque(maxlen=100)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    num_envs, num_steps = 4, 128
    device = "cpu"
    envs = make_envs(num_envs=num_envs, seed=seed)
    agent = Agent(envs).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=2.5e-4, eps=1e-5)
    num_iterations = total_timesteps // (num_steps * num_envs)

    gamma, gae_lambda = 0.99, 0.95

    next_obs, next_done = None, None

    for _ in range(num_iterations):
        rollout_dict = collect_rollout(envs, num_steps, agent=agent, device="cpu", next_obs=next_obs, next_done=next_done)

        # { rollout_dict
                # "obs": obs,
                # "actions": actions,
                # "logprobs": logprobs,
                # "rewards": rewards,
                # "dones": dones,
                # "values": values,
                # "next_value": next_value,
                # "next_done": next_done,
                # }

        next_obs = rollout_dict["next_obs"]
        next_done = rollout_dict["next_done"]

        recent_returns.extend(rollout_dict["episode_returns"])
        if len(recent_returns) == 100 and np.mean(recent_returns) >= target_return:
            return agent, float(np.mean(recent_returns))
        

        advantages, returns = compute_gae(rollout_dict["rewards"], rollout_dict["values"], rollout_dict["dones"], rollout_dict["next_value"], rollout_dict["next_done"], gamma, gae_lambda)

        metrics_dict = ppo_update(
                agent,
                optimizer,
                rollout_dict,
                advantages,
                returns,
                clip_coef=0.2,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
                update_epochs=4,
                num_minibatches=4,
        )

        print({k: round(v, 4) for k, v in metrics_dict.items()})

    final = float(np.mean(recent_returns)) if recent_returns else 0.0
    return agent, final
