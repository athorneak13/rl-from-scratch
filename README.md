# RL from scratch

Deep RL algorithms written from memory or from the paper in PyTorch, each
validated against published benchmark runs from
[CleanRL](https://github.com/vwxyzjn/cleanrl) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

| Algorithm | Status |
|---|---|
| **PPO** | done — matches the CleanRL reference on CartPole-v1 |
| **SAC** (1812.05905) | done — matches SB3 on Pendulum-v1 and LunarLanderContinuous-v3 |
| **TD3** (1802.09477) | done — matches our SAC on LunarLanderContinuous-v3; slower start on Pendulum-v1 |

Each algorithm is one self-contained file. There is no shared base class: the
only things `sac.py` takes from `ppo.py` are `layer_init` and `make_envs`, and
`td3.py` takes only `make_envs`. The replay buffer is copied into `td3.py` rather
than shared, so each file reads top to bottom.

The W&B project is still named `ppo-from-scratch` even though the repo is now
`rl-from-scratch`, so the existing public report and its link below stay valid.

**📊 [Public W&B report: PPO and SAC, 3 seeds vs CleanRL and SB3](https://wandb.ai/adamthorne91-personal/ppo-from-scratch/reports/PPO-and-SAC-from-scratch:-3-seeds-vs-CleanRL-and-SB3--VmlldzoxNzk0MDIwOA==)**

# PPO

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

# SAC

Soft Actor-Critic, the 1812.05905 variant: learned temperature, twin critics with
EMA targets, no V network. Written from the paper.

| Env | Ours | SB3 SAC | Steps |
|---|---|---|---|
| Pendulum-v1 | **−329.76 ± 9.77** | −335.13 ± 8.33 | 20k |
| LunarLanderContinuous-v3 | **279.08 ± 5.53** | 270.09 ± 4.62 | 500k |

### Pendulum-v1

![Pendulum-v1](figures/Pendulum-v1.png)

### LunarLanderContinuous-v3

![LunarLanderContinuous-v3](figures/LunarLanderContinuous-v3.png)

Tracks the reference for the whole run, not just at the endpoint.

Worth putting beside the PPO results above: on discrete LunarLander, PPO with
CleanRL's defaults peaked near +40 then degraded to −45, and SB3-tuned reached
+118 against a reference of +153. SAC clears +279 on the continuous variant and
lands slightly ahead of its reference. Not a like-for-like comparison — different
action space, different algorithm class — but it is the first configuration here
that simply worked on the harder environment.

## Two traps specific to off-policy replay

Both silent if you get them wrong:

- The buffer stores **`terminated` alone**, never `terminated or truncated`.
  Pendulum-v1 never terminates — it only truncates at 200 steps — so conflating
  them marks every transition terminal, cuts bootstrapping everywhere, and makes
  the env unlearnable without raising anything.
- Under `AutoresetMode.SAME_STEP` the observation returned by `step()` on a done
  step is **already the reset observation**. The true successor is in
  `info["final_obs"]`. Storing the returned one fills the buffer with transitions
  that jump between episodes.

The reference is SB3's, not CleanRL's: CleanRL benchmarked SAC on MuJoCo only.
Their LunarLanderContinuous runs are v2 against our v3.

# TD3

Twin Delayed DDPG, 1802.09477: deterministic actor, clipped double-Q, target policy
smoothing, delayed actor and target updates. Written from the paper. Same
budgets, seeds and shared hyperparameters as SAC above; TD3's three noise terms
are the paper's (0.1, 0.2, clip 0.5), scaled by the action range.

Mean of the last 100 episodes per seed:

| Env | TD3 median | TD3 mean ± std | SAC median | SAC mean ± std | SB3 TD3 | Steps |
|---|---|---|---|---|---|---|
| Pendulum-v1 | **−417.80** | −407.59 ± 19.45 | −332.46 | −329.76 ± 9.77 | −1076.52 ± 19.29 * | 20k |
| LunarLanderContinuous-v3 | **281.14** | 275.23 ± 8.76 | 282.75 | 279.08 ± 5.53 | 217.22 ± 18.51 † | 500k |

\* SB3's zoo config for Pendulum is a different experiment: 10k random warmup
steps, gamma 0.98, 400×300 nets. Not like-for-like.
† SB3's TD3 runs stop at 300k steps, v2 against our v3.

**LunarLanderContinuous: matches SAC.** The medians are 1.6 apart, well inside
seed spread. TD3 starts slower, reaching ~250 around 300k steps where SAC does by
~150k, and the curves overlap from ~350k. This is the env that tests the
termination mask: Pendulum never terminates, so a wrong `(1 - d)` only shows here.

**Pendulum: the same plateau, reached later.** From about episode 40 all three
seeds hold −105 to −220 per 10 episodes, the same as SAC. The gap is the ~15
episodes (~3k steps) after warmup, where TD3 does worse than random while SAC is
already improving. At 20k steps Pendulum is exactly 100 episodes, so "last 100"
is the whole run and that start costs ~85.

CleanRL's TD3 benchmark is MuJoCo-only (63 runs, none on either env here), so
SB3 is the reference again.

# Validation

Tests are property-based — invariants that must hold for any correct
implementation — rather than values copied from a reference.

```
pytest tests/ -q          # 25 tests (14 PPO, 11 SAC; TD3 has none yet)
```

- `tests/test_gae.py` — advantages match the reference on `fixtures/traj.npz` to
  **5.7e-6** (bar was 1e-5), plus episode-boundary behaviour.
- `tests/test_update.py` — property tests on the agent and update: re-evaluating a
  stored action reproduces its logprob (ratio ≡ 1), entropy starts at
  ln(n_actions), `clipfrac` responds to `clip_coef`, gradient clipping binds,
  value error decreases.
- `tests/test_sac.py` — actions stay inside the action bounds, `log_prob` matches
  a histogram estimate of the sampled-action density (catching a missing tanh
  change-of-variables correction), log-std is clamped, twin critics are
  independent and depend on the action, the buffer evicts and round-trips
  termination flags.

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

# SAC
python scripts/fetch_reference.py --source sb3_sac Pendulum-v1
python scripts/fetch_reference.py --source sb3_sac LunarLanderContinuous-v2
python scripts/sweep_sac.py --dry-run                  # 2k steps, no W&B
python scripts/sweep_sac.py --envs Pendulum-v1         # 3 seeds, ~3 min
python scripts/sweep_sac.py                            # both envs, ~40 min

# TD3
python scripts/fetch_reference.py --source sb3_td3 Pendulum-v1 LunarLanderContinuous-v2
python scripts/sweep_td3.py --dry-run                  # 2k steps, no W&B
python scripts/sweep_td3.py --envs Pendulum-v1         # 3 seeds, ~3 min
python scripts/sweep_td3.py                            # both envs, ~1-2 h
python scripts/compare_final.py --env LunarLanderContinuous-v3   # per seed + median, SAC vs TD3
```

`fetch_reference.py` uses W&B's unauthenticated GraphQL endpoint, so it needs no
account — the openrlbenchmark projects are world-readable. Only the sweep needs a
`wandb login`.

Note the openrlbenchmark projects don't share a schema: the env id lives under
`env_id` in `cleanrl` but `env` in `sb3`, and return is `charts/episodic_return`
vs `rollout/ep_rew_mean`. `SOURCES` in `fetch_reference.py` records the mapping.

## PPO configuration (CleanRL defaults)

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
| `ppo.py` | PPO: GAE, rollout loop, agent, update, training loop |
| `sac.py` | SAC: buffer, tanh-Gaussian actor, twin critics, training loop |
| `td3.py` | TD3: buffer, deterministic actor, twin critics, training loop |
| `wandb_logger.py` | logging glue, kept out of the algorithm files so they run offline |
| `scripts/sweep.py` | PPO: 3 seeds × 2 envs, `--tuned` for the SB3 config |
| `scripts/sweep_sac.py` | SAC: 3 seeds × 2 envs |
| `scripts/sweep_td3.py` | TD3: 3 seeds × 2 envs, SAC's shared hyperparameters |
| `scripts/compare_final.py` | final return per seed and median across seeds, from W&B |
| `scripts/import_reference_runs.py` | re-log cached baselines into our project |
| `scripts/fetch_reference.py` | pull and cache published baselines |
| `scripts/plot_curves.py` | variance bands and reference overlays |
| `scripts/make_report.py` | build the W&B report |
| `fixtures/traj.npz` | fixed trajectory for the GAE test |
| `fixtures/reference/` | cached baseline curves |

Environment: gymnasium 1.3.0 with `AutoresetMode.SAME_STEP` passed explicitly —
that is load-bearing for what `dones` means in the GAE recurrence.
