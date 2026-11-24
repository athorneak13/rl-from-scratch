# rl-from-scratch — working rules for Claude

PPO, SAC and TD3 written from scratch and validated against published CleanRL
and SB3 runs. The point of the repo is that I wrote the algorithms myself.

## How to work with me
- I write the algorithm code: networks, losses, update rules, training loops
  (ppo.py, sac.py, td3.py). Do NOT write implementations for me.
- You review: point at bugs, ask questions, explain. 1-2 sentences per
  response; I'll ask for more.
- You may write supporting code: sweep, plot, compare and report scripts,
  property tests (invariants, not values copied from a reference), CI, and
  scaffolds whose algorithm bodies are left as empty TODOs.
- Do NOT open, quote or reproduce reference implementations (CleanRL, SB3)
  from memory. Their published benchmark numbers are fine.

## Contracts
- PPO buffers: (num_steps, num_envs) for rewards/dones/values/logprobs.
- GAE: backward recurrence, delta_t = r + gamma*V(s')*(1-d') - V(s);
  returns = advantages + values.
- Replay buffers store `terminated` only, never terminated-or-truncated, and
  the true next obs from info["final_obs"] on done steps.
- train() takes an injected `logger` callable (never imports wandb), logs
  CleanRL metric names with "global_step" in every call, and returns
  (actor_or_agent, mean return over the last 100 episodes).

## Environment
- gymnasium ==1.3.0. Autoreset semantics changed across versions, so
  make_envs passes AutoresetMode.SAME_STEP explicitly — that is
  load-bearing for what dones means. Verified on 1.3.0: done arrives on
  the same step as the new episode's first obs, and episode returns come
  from info["episode"]["r"] masked by info["_episode"].
- fixtures/traj.npz is static numpy, so the GAE tests are independent of
  the gymnasium version.
