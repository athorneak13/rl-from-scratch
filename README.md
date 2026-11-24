# RL from scratch

[![tests](https://github.com/athorneak13/rl-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/athorneak13/rl-from-scratch/actions/workflows/tests.yml)

PPO, SAC and TD3 implemented from scratch in PyTorch, without consulting
reference implementations, each validated against published benchmark runs from
[CleanRL](https://github.com/vwxyzjn/cleanrl) and
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

![PPO, SAC and TD3 against published references](figures/hero.png)

Final return is the mean of the last 100 training episodes per seed, then
mean ± std across seeds. Against SB3 the curves above are drawn as a rolling
100-episode mean, which is what SB3 logs.

| Algorithm | Env | Steps | Seeds | Ours | Reference | Verdict |
|---|---|---|---|---|---|---|
| PPO | CartPole-v1 | 500k | 3 | **493 ± 3** | 490 ± 6 (CleanRL) | matches |
| PPO, SB3-tuned | LunarLander-v3 | 1M | 10 | **117 ± 9** | 153 ± 28 (SB3, v2; seeds 121 / 149 / 190) | inside SB3's seed spread |
| SAC (1812.05905) | Pendulum-v1 | 20k | 3 | **−330 ± 10** | −335 ± 8 (SB3) | matches |
| SAC | LunarLanderContinuous-v3 | 500k | 3 | **279 ± 6** | 270 ± 5 (SB3, v2) | matches |
| TD3 (1802.09477) | Pendulum-v1 | 20k | 3 | **−408 ± 19** | −330 ± 10 (our SAC) | same plateau, slower start |
| TD3 | LunarLanderContinuous-v3 | 500k | 3 | **275 ± 9** | 279 ± 6 (our SAC); 217 ± 19 (SB3, v2, 300k) | matches SAC |

`python scripts/make_hero.py --entity YOUR_ENTITY` redraws the figure; every
number in it is computed from the runs, not typed in.

Each algorithm is one self-contained file. There is no shared base class: the
only things `sac.py` takes from `ppo.py` are `layer_init` and `make_envs`, and
`td3.py` takes only `make_envs`. The replay buffer is copied into `td3.py` rather
than shared, so each file reads top to bottom.

**How this was built.** I wrote every algorithm file (`ppo.py`, `sac.py`,
`td3.py`) myself. Claude Code worked as a reviewer
under the rules in [CLAUDE.md](CLAUDE.md): it pointed at bugs and asked questions,
but didn't write the algorithms or read reference implementations. It did write
supporting code: the sweep, plotting and comparison scripts, property tests, and CI.

The W&B project is still named `ppo-from-scratch` even though the repo is now
`rl-from-scratch`, so the existing public report and its link below stay valid.

**📊 [Public W&B report: PPO and SAC, 3 seeds vs CleanRL and SB3 (predates TD3 and the ablations)](https://wandb.ai/adamthorne91-personal/ppo-from-scratch/reports/PPO-and-SAC-from-scratch:-3-seeds-vs-CleanRL-and-SB3--VmlldzoxNzk0MDIwOA==)**

# PPO

## Results

Mean of the last 100 episodes per seed, ± std across seeds. Figures show the
mean with a min–max band.

| Environment | Config | Seeds | Ours | Reference |
|---|---|---|---|---|
| CartPole-v1 | CleanRL defaults | 3 | **493.21 ± 2.61** | 490.04 ± 6.12 (CleanRL) |
| LunarLander-v3 | CleanRL defaults | 3 | **−45.04 ± 24.28** | — |
| LunarLander-v3 | SB3-tuned | 10 | **117.19 ± 9.35** | 153.18 ± 28.35 (SB3, v2, 3 seeds) |

### CartPole-v1 — matches the reference

![CartPole-v1](figures/CartPole-v1.png)

The curves overlap for the whole run, not only at the endpoint.

### LunarLander-v3 — hyperparameter sensitivity

![LunarLander-v3](figures/LunarLander-v3.png)

**The same implementation, unchanged, spans −45 to +117 depending only on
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

- With defaults, the rolling return peaks around +20 between 450k and 650k, then
  **degrades** to −45. All three seeds decline, so it's the configuration rather
  than seed noise.
- The tuned run tracks SB3 closely to ~650k, then plateaus near 115 while SB3's
  mean continues to ~185. The next section tests whether that gap is real.

The reference here is Stable-Baselines3, not CleanRL: CleanRL's classic-control
benchmark covers CartPole-v1, Acrobot-v1 and MountainCar-v0 only and never
included LunarLander. SB3's runs are on v2; ours are on v3, since v2 is
deregistered in gymnasium 1.3.

### Is the gap to SB3 real? Three ablations and ten seeds

The tuned config is `dict(HPARAMS, ...)`, so besides the zoo settings it silently
inherits CleanRL defaults that SB3's PPO doesn't use. Each was switched to SB3's
behaviour on its own (`sweep.py --tuned --ablation NAME`):

| Ablation | What changes | Seeds | Median | Mean ± std |
|---|---|---|---|---|
| — (tuned baseline) | | 10 | 119.1 | 117.2 ± 9.4 |
| `no_vclip` | value clipping off (SB3's default) | 10 | 119.0 | 122.6 ± 11.2 |
| `trunc_boot` | bootstrap through time-limit truncation, as SB3 does | 3 | 119.0 | 116.7 ± 3.2 |
| `no_vclip_trunc_boot` | both of the above | 3 | 120.4 | 122.2 ± 3.5 |
| `const_lr` | constant 3e-4 instead of 2.5e-4 annealed to 0 | 3 | 99.6 | 97.5 ± 9.8 |

![PPO ablations on LunarLander-v3](figures/ablations/LunarLander-v3_ablations.png)

**None of them closes the gap, and the gap itself isn't established.**

- **Value clipping** looked like +11 on 3 seeds. On 10 seeds the medians are
  identical; the 95% bootstrap interval on the difference in means is
  [−3.3, +14.7], and a random no-clip seed beats a random baseline seed 59% of
  the time. The 3-seed result was seed luck. (`ppo.py` explains why ±0.2 value
  clipping *should* hurt at LunarLander's return scale; in practice it doesn't
  measurably.)
- **Truncation bootstrapping** changes nothing measurable, alone or combined.
- **A constant LR is clearly worse**: every seed lands at or below the baseline's
  worst. It changes the rate as well as the schedule, so which half hurts is
  untested.
- **SB3's 153 is three seeds of 121, 149 and 190.** Their worst seed is inside
  our range (97–130), and their mean is pulled up by one outlier. With n=3 on
  their side there is no evidence our PPO underperforms theirs.

What's left untested is the environment version: SB3 ran v2, we run v3. With
default settings the v3 changes are a wind reset (wind is off by default), a
determinism fix and wider declared observation bounds, so a large effect is
unlikely, and gymnasium 1.3 no longer ships v2.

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

Slightly behind SB3 between ~50k and ~150k steps, then on top of it for the rest
of the run.

Worth putting beside the PPO results above: on discrete LunarLander, PPO with
CleanRL's defaults peaked near +40 then degraded to −45, and SB3-tuned reached
+117, inside the spread of SB3's own seeds. SAC clears +279 on the continuous variant and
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
seed spread. TD3 starts slower, reaching ~240 around 300k steps where SAC passes
250 by ~170k, and the curves overlap from ~350k. Over the 300k steps SB3 ran, our
TD3 tracks SB3's TD3 curve closely, so the slower start looks like TD3 rather than
our implementation. This is the env that tests the termination mask: Pendulum
never terminates, so a wrong `(1 - d)` only shows here.

**Pendulum: the same plateau, reached later.** From about episode 40 all three
seeds hold −105 to −220 per 10 episodes, the same as SAC. The gap is the ~15
episodes (~3k steps) after warmup, where TD3 does worse than random while SAC is
already improving. At 20k steps Pendulum is exactly 100 episodes, so "last 100"
is the whole run and that start costs ~85.

### Why TD3 starts slower on Pendulum: a hypothesis, tested and rejected

![TD3 slow start](figures/td3_slow_start.png)

**Measured:** once TD3's deterministic actor takes over from random warmup, ~40–50%
of its actions sit at the torque limit for several thousand steps, against ~7%
for SAC (left). Over steps 2k–5k, 47% of the actor's pre-tanh values are past ±3,
where tanh's slope is below 0.01. Both drop off around step 5k, when TD3 recovers.

**Hypothesis:** a critic fit on 1,000 random transitions points the actor at a
bound, tanh saturates, its gradient vanishes, and the actor is slow to come back.

**Intervention:** an L2 penalty on the actor's pre-tanh value (`pretanh_penalty`
in `td3.py`, off by default), 3 seeds per strength:

| | At torque limit, 1k–5k | Pre-tanh past ±3, 2k–5k | Episodes 6–25 | Episodes 41–100 | Median final |
|---|---|---|---|---|---|
| SAC | 7% | — | −780 | −145 | −332.5 |
| TD3 | 42% | 47% | −1,129 | −153 | −417.8 |
| TD3, penalty 0.01 | 31% | 1% | −1,170 | −157 | −432.3 |
| TD3, penalty 0.1 | 10% | 0% | −1,234 | −162 | −455.6 |
| TD3, penalty 1.0 | 0% | 0% | −1,293 | −187 | −520.5 |

**Result: rejected.** The penalty removes the saturation (at 0.1, TD3 is at the
limit about as often as SAC), and the early returns get *worse*, monotonically in
the penalty (right). Saturation coincides with the slow start but doesn't cause
it. A likely reading is that full torque is genuinely useful for swinging a
pendulum up, so holding the actor off it costs return. The remaining candidate is
how the two explore after warmup: fixed Gaussian noise on a deterministic action
against a learned entropy bonus. That one is untested.

`python scripts/td3_slow_start.py` reruns all of it (~20 min) and redraws the
figure; per-run data is in `results/td3_slow_start.json`.

CleanRL's TD3 benchmark is MuJoCo-only (63 runs, none on either env here), so
SB3 is the reference again.

# Validation

Tests are property-based — invariants that must hold for any correct
implementation — rather than values copied from a reference.

```
pytest tests/ -q          # 47 tests (18 PPO, 11 SAC, 18 TD3)
```

- `tests/test_gae.py` — advantages match the reference on `fixtures/traj.npz` to
  **5.7e-6** (bar was 1e-5), plus episode-boundary behaviour.
- `tests/test_update.py` — property tests on the agent and update: re-evaluating a
  stored action reproduces its logprob (ratio ≡ 1), entropy starts at
  ln(n_actions), `clipfrac` responds to `clip_coef`, gradient clipping binds,
  value error decreases.
- `tests/test_truncation.py` — with `bootstrap_truncation=True`, only time-limit
  steps change, by exactly γ·V(true final obs) rather than the reset obs, and
  `done` stays set so GAE doesn't carry across the reset; with it off, nothing
  changes.
- `tests/test_sac.py` — actions stay inside the action bounds, `log_prob` matches
  a histogram estimate of the sampled-action density (catching a missing tanh
  change-of-variables correction), log-std is clamped, twin critics are
  independent and depend on the action, the buffer evicts and round-trips
  termination flags.
- `tests/test_td3.py` — the actor is deterministic, stays inside the action bounds
  and reaches them, its bounds are registered buffers (so `.to(device)` and the
  target actor's `load_state_dict` carry them); the critic depends on the action;
  the actor loss backpropagates through Q1 into the actor; target smoothing noise
  is clipped to ±`noise_clip·action_scale`, scaled by the action range, clamped to
  the bounds and carries no gradient; the soft update is a Polyak average; the
  actor and all three targets update once per `policy_frequency` critic updates;
  the copied replay buffer hasn't drifted from SAC's.

The TD3 and truncation tests were each checked by reintroducing the bug they
target and confirming the test fails.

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
python scripts/td3_slow_start.py                       # Pendulum slow-start study, ~20 min

# PPO LunarLander ablations
python scripts/sweep.py --tuned --envs LunarLander-v3 --seeds 1 2 3 4 5 6 7 8 9 10
python scripts/sweep.py --tuned --ablation no_vclip --envs LunarLander-v3 --seeds 1 2 3 4 5 6 7 8 9 10
python scripts/sweep.py --tuned --ablation trunc_boot --envs LunarLander-v3   # also const_lr, no_vclip_trunc_boot
python scripts/compare_final.py --env LunarLander-v3 --algos ppo_tuned ppo_tuned_no_vclip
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
| `scripts/td3_slow_start.py` | TD3's slow Pendulum start: saturation measurements and the causal test |
| `scripts/make_hero.py` | the figure at the top of this README |
| `results/` | per-run data behind the TD3 slow-start study |
| `scripts/import_reference_runs.py` | re-log cached baselines into our project |
| `scripts/fetch_reference.py` | pull and cache published baselines |
| `scripts/plot_curves.py` | variance bands and reference overlays |
| `scripts/make_report.py` | build the W&B report |
| `fixtures/traj.npz` | fixed trajectory for the GAE test |
| `fixtures/reference/` | cached baseline curves |

Environment: gymnasium 1.3.0 with `AutoresetMode.SAME_STEP` passed explicitly —
that is load-bearing for what `dones` means in the GAE recurrence.
