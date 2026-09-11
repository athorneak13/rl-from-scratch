

"""PPO from scratch."""

import numpy as np
import torch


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

    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make(env_id) for _ in range(num_envs)]
    )
    envs.reset(seed=seed)
    return envs


def collect_rollout(envs, num_steps, agent=None, device="cpu", seed=None):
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


    if seed is not None:
        torch.manual_seed(seed)
        next_obs, _ = envs.reset(seed=seed)
    else:
        next_obs, _ = envs.reset()

    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(N, device=device)   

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

        next_obs, reward, term, trunc, _ = envs.step(action.cpu().numpy())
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
    }
