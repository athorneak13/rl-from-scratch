# PPO from scratch — day 1

## Objective
env loop, rollout storage, GAE. Deliverable: my compute_gae matches
CleanRL's on fixtures/traj.npz to atol=1e-5.

## How to work with me
- I write the code. You review, ask questions, point at bugs.
- Do NOT write implementations for me. Do NOT paste CleanRL code.
- Do NOT open cleanrl/ppo.py until I say "check step".
- 1-2 sentences per response. I'll ask for more.

## Contracts
- Buffers: (num_steps, num_envs) for rewards/dones/values/logprobs
- GAE: backward recurrence, delta_t = r + gamma*V(s')*(1-d') - V(s)
- returns = advantages + values

## Environment
- gymnasium ==1.3.0. Autoreset semantics changed across versions, so
  make_envs passes AutoresetMode.SAME_STEP explicitly — that is
  load-bearing for what dones means. Verified on 1.3.0: done arrives on
  the same step as the new episode's first obs, and episode returns come
  from info["episode"]["r"] masked by info["_episode"].
- fixtures/traj.npz is static numpy, so the GAE tests are independent of
  the gymnasium version.