

"""PPO from scratch."""

import numpy as np
import torch
from torch import nn
from torch.distributions.categorical import Categorical
import random
import time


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


def collect_rollout(envs, num_steps, agent=None, device="cpu", next_obs=None, next_done=None, gamma=0.99, bootstrap_truncation=False):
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
        if bootstrap_truncation and agent:
            truncated_not_terminated_envs = np.where(np.logical_and(trunc, ~term))[0]
            for env in truncated_not_terminated_envs:
                final_obs = torch.as_tensor(info["final_obs"][env], device=device, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    rewards[t, env] += gamma * agent.get_value(final_obs).item()
            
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
    clip_vloss=False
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
    b_values = batch["values"].reshape(-1)
    

    batch_size = b_obs.shape[0]
    minibatch_size = batch_size // num_minibatches
    inds = np.arange(batch_size)
    metrics = {k: [] for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac")}

    for epoch in range(update_epochs):
        np.random.shuffle(inds)
        for start in range(0, batch_size, minibatch_size):
            mb_inds = inds[start:start + minibatch_size]
            _, new_logprobs, new_entropy, new_value = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])

            # Value clipping (clip_vloss=True). v_clipped is a third quantity, not a
            # write-back: the old prediction plus a capped step toward the new one.
            #
            #   v_clipped = b_values + clamp(new_value - b_values, -clip_coef, +clip_coef)
            #
            # max() of the two squared errors picks whichever candidate is FURTHER
            # from the target, so a large move in the right direction gets shut off
            # while a wrong-direction move keeps its corrective gradient.
            #
            # returns = 10, b_values = 2, clip_coef = 0.2
            #
            #   moving toward the target:  new_value = 8
            #     unclipped  (8 - 10)^2                  =  4.0
            #     v_clipped  = 2 + clamp(+6, ±0.2) = 2.2
            #     clipped    (2.2 - 10)^2               = 60.8   <- max
            #     selected branch is saturated inside the clamp, so d/dw = 0.
            #     Critic is frozen for this sample.
            #
            #   moving away from the target:  new_value = 1
            #     unclipped  (1 - 10)^2                  = 81.0  <- max
            #     v_clipped  = 2 + clamp(-1, ±0.2) = 1.8
            #     clipped    (1.8 - 10)^2               = 67.2
            #     unclipped branch has a live gradient. Correction survives.
            #
            # The mechanism mirrors the policy clip; the threshold does not. clip_coef
            # bounds a unitless probability RATIO in the policy loss and a DIFFERENCE
            # IN RETURNS here. CartPole returns span ~10-100, LunarLander ~-200-300,
            # so ±0.2 shuts the critic off for nearly every useful update. Kept only
            # to match the CleanRL reference config.

            
            vloss_unclipped = (new_value.flatten() - b_returns[mb_inds])**2
            if clip_vloss:
                v_clipped = b_values[mb_inds] + torch.clamp(new_value.flatten() - b_values[mb_inds], -clip_coef, clip_coef)
                vloss_clipped = (v_clipped - b_returns[mb_inds])**2
                v_loss = 0.5 * torch.max(vloss_clipped, vloss_unclipped).mean()
            else:
                v_loss = 0.5 * vloss_unclipped.mean()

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

"""
train needs all of these parameters
train(env_id="CartPole-v1", seed=1, total_timesteps=500_000, logger=logger,
      num_envs=4, num_steps=128, lr=2.5e-4, anneal_lr=True,
      gamma=0.99, gae_lambda=0.95, update_epochs=4, num_minibatches=4,
      clip_coef=0.2, clip_vloss=True, ent_coef=0.01, vf_coef=0.5,
      max_grad_norm=0.5)
"""

def train(
        env_id="CartPole-v1", 
        seed=1, 
        total_timesteps=500_000, 
        logger=None, 
        num_envs=4, 
        num_steps=128, 
        lr=2.5e-4, 
        anneal_lr=True,
        gamma=0.99, 
        gae_lambda=0.95, 
        update_epochs=4, 
        num_minibatches=4,
        clip_coef=0.2, 
        clip_vloss=True, 
        ent_coef=0.01, 
        vf_coef=0.5,
        max_grad_norm=0.5,
        device="cpu", 
        bootstrap_truncation=False

    ):
    """Train for total_timesteps // (num_steps * num_envs)

    Returns:
        (agent, rolling_mean_at_stop)
    """

    if logger is None:
        logger = lambda _: None
    global_step = 0
    start_time = time.time()

    from collections import deque      # or at module top with the other imports
    recent_returns = deque(maxlen=100)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    
    
    envs = make_envs(env_id=env_id, num_envs=num_envs, seed=seed)
    agent = Agent(envs).to(device)

    # eps=1e-5, not torch's 1e-8 default. Deliberate — CleanRL does the same.
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    num_iterations = total_timesteps // (num_steps * num_envs)

    

    next_obs, next_done = None, None

    for iteration in range(num_iterations):
        if anneal_lr:
            frac = 1.0 - iteration/num_iterations
            optimizer.param_groups[0]["lr"] = frac * lr
        
        rollout_dict = collect_rollout(envs, num_steps, agent=agent, device=device, next_obs=next_obs, next_done=next_done, gamma=gamma, bootstrap_truncation=bootstrap_truncation)
        recent_returns.extend(rollout_dict["episode_returns"])

        # rollout dict {
        #         "obs": obs,
        #         "actions": actions,
        #         "logprobs": logprobs,
        #         "rewards": rewards,
        #         "dones": dones,
        #         "values": values,
        #         "next_value": next_value,
        #         "next_done": next_done,
        #         "episode_returns": episode_returns,
        #         "next_obs": next_obs
        #     }

        global_step += num_envs * num_steps 

        for r in rollout_dict["episode_returns"]:
            logger({"charts/episodic_return": r, "global_step": global_step})


        
        
        next_obs = rollout_dict["next_obs"]
        next_done = rollout_dict["next_done"]
        

        advantages, returns = compute_gae(rollout_dict["rewards"], rollout_dict["values"], rollout_dict["dones"], rollout_dict["next_value"], rollout_dict["next_done"], gamma, gae_lambda)

        metrics_dict = ppo_update(
                agent,
                optimizer,
                rollout_dict,
                advantages,
                returns,
                clip_coef=clip_coef,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                update_epochs=update_epochs,
                num_minibatches=num_minibatches,
                clip_vloss=clip_vloss
        )

        logger({
            "losses/policy_loss":   metrics_dict["pg_loss"],
            "losses/value_loss":    metrics_dict["v_loss"],
            "losses/entropy":       metrics_dict["entropy"],
            "losses/approx_kl":     metrics_dict["approx_kl"],
            "losses/clipfrac":      metrics_dict["clipfrac"],
            "charts/learning_rate": optimizer.param_groups[0]["lr"],
            "charts/SPS":           global_step / (time.time() - start_time),
            "global_step":          global_step,
        })

        if iteration % 50 == 0:
            print({k: round(v, 4) for k, v in metrics_dict.items()})

    final = float(np.mean(recent_returns)) if recent_returns else 0.0
    return agent, final
