# PPO from scratch

PPO implemented from memory in PyTorch — GAE, rollout storage, clipped surrogate,
value-loss clipping, entropy bonus, gradient clipping — then validated against
published benchmark runs from
[CleanRL](https://github.com/vwxyzjn/cleanrl) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

**📊 [Public W&B report: 3 seeds vs CleanRL and SB3](https://wandb.ai/adamthorne91-personal/ppo-from-scratch/reports/PPO-from-scratch:-3-seeds-vs-CleanRL-and-SB3--VmlldzoxNzkzNTIyNw==)**

## Results

3 seeds per configuration. Mean of the last 100 episodes per seed, ± std across
seeds. Figures show the mean with a min–max band.

| Environment | Config | Ours | Reference |
|---|---|---|---|
| CartPole-v1 | CleanRL defaults | **493.21 ± 2.61** | 490.04 ± 6.12 (CleanRL) |
| LunarLander-v3 | CleanRL defaults | **−45.04 ± 24.28** | — |
| LunarLander-v3 | SB3-tuned | **118.44 ± 9.23** | 153.18 ± 28.35 (SB3, v2) |

### CartPole-v1 — matches the reference

![CartPole-v1](figures/CartPole-v1.png)

The curves overlap for the whole run, not only at the endpoint.

### LunarLander-v3 — hyperparameter sensitivity

![LunarLander-v3](figures/LunarLander-v3.png)

**The same implementation, unchanged, spans −45 to +118 depending only on
hyperparameters.** Seed variance also tightens by more than half.

| | CleanRL defaults | SB3-tuned |
|---|---|---|
| n_envs × n_steps | 4 × 128 | 16 × 1024 |
| batch / minibatch | 512 / 128 | 16384 / 64 |
| gamma | 0.99 | **0.999** |
| gae_lambda | 0.95 | 0.98 |

The dominant term is almost certainly `gamma`. At 0.99 the effective horizon is
~100 steps; LunarLander episodes run to 1000 and the landing bonus arrives at the
very end, so the reward that actually defines the task gets discounted into
irrelevance. At 0.999 the horizon matches the episode length.

Two things the plot shows that the table doesn't:

- With defaults, return peaks near +40 around 450k then **degrades** to −45. All
  three seeds decline, so it's the configuration rather than seed noise.
- The tuned run tracks SB3 closely to ~650k, then plateaus near 115 while SB3
  continues to ~185. **The gap is not fully closed** — something beyond these
  four hyperparameters still separates them.

The reference here is Stable-Baselines3, not CleanRL: CleanRL's classic-control
benchmark covers CartPole-v1, Acrobot-v1 and MountainCar-v0 only and never
included LunarLander. SB3's runs are on v2; ours are on v3, since v2 is
deregistered in gymnasium 1.3.

## Caveat worth reading

On CartPole and on the default-config LunarLander runs, `losses/clipfrac` sits
near zero for the entire run: the policy clip — PPO's defining mechanism —
essentially never engages, because updates stay well inside the trust region.
Matching a reference under those conditions is weaker evidence of a correct
*clipped* objective than it appears. The SB3-tuned config is the first setting
where the clip actually binds (clipfrac ≈ 0.08).

## Validation

GAE was validated before any training, against a fixed trajectory:

```
pytest tests/ -q          # 14 tests
```

- `tests/test_gae.py` — advantages match the reference on `fixtures/traj.npz` to
  **5.7e-6** (bar was 1e-5), plus episode-boundary behaviour.
- `tests/test_update.py` — property tests on the agent and update: re-evaluating a
  stored action reproduces its logprob (ratio ≡ 1), entropy starts at
  ln(n_actions), `clipfrac` responds to `clip_coef`, gradient clipping binds,
  value error decreases.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest tests/ -q                                       # validate GAE and the update
python scripts/fetch_reference.py --survey             # what's published where
python scripts/fetch_reference.py CartPole-v1          # CleanRL curves
python scripts/fetch_reference.py --source sb3 LunarLander-v2
python scripts/sweep.py --dry-run                      # 20k steps, no W&B
python scripts/sweep.py                                # 6 runs, ~7 min
python scripts/sweep.py --tuned --envs LunarLander-v3  # 3 runs, ~4 min
python scripts/plot_curves.py --env CartPole-v1 --entity YOUR_ENTITY
python scripts/make_report.py --entity YOUR_ENTITY
```

`fetch_reference.py` uses W&B's unauthenticated GraphQL endpoint, so it needs no
account — the openrlbenchmark projects are world-readable. Only the sweep needs a
`wandb login`.

Note the openrlbenchmark projects don't share a schema: the env id lives under
`env_id` in `cleanrl` but `env` in `sb3`, and return is `charts/episodic_return`
vs `rollout/ep_rew_mean`. `SOURCES` in `fetch_reference.py` records the mapping.

## Configuration (CleanRL defaults)

| | |
|---|---|
| envs × steps | 4 × 128 (batch 512) |
| learning rate | 2.5e-4, annealed linearly to 0 |
| γ, λ | 0.99, 0.95 |
| epochs × minibatches | 4 × 4 |
| clip coef | 0.2 (policy and value) |
| entropy, value coef | 0.01, 0.5 |
| max grad norm | 0.5 |
| Adam eps | 1e-5 (not torch's 1e-8 default) |

## Layout

| Path | |
|---|---|
| `ppo.py` | everything: GAE, rollout loop, agent, update, training loop |
| `wandb_logger.py` | logging glue, kept out of `ppo.py` so it runs offline |
| `scripts/sweep.py` | 3 seeds × 2 envs, `--tuned` for the SB3 config |
| `scripts/fetch_reference.py` | pull and cache published baselines |
| `scripts/plot_curves.py` | variance bands and reference overlays |
| `scripts/make_report.py` | build the W&B report |
| `fixtures/traj.npz` | fixed trajectory for the GAE test |
| `fixtures/reference/` | cached baseline curves |

Environment: gymnasium 1.3.0 with `AutoresetMode.SAME_STEP` passed explicitly —
that is load-bearing for what `dones` means in the GAE recurrence.
