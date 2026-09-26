"""Create the public W&B report for the 3-seed sweep.

Run after scripts/sweep.py. Prints the report URL to paste into the README.

Usage:
    python scripts/make_report.py --entity adamthorne91-personal
"""

import argparse

import wandb_workspaces.reports.v2 as wr
from wandb_workspaces.expr import Config

# A report can only chart runsets the viewer's key can read, and an org-managed
# key is blocked from other entities' projects — so reference curves are imported
# into this project by scripts/import_reference_runs.py rather than charted from
# openrlbenchmark directly. They carry exp_name=*_reference and a `source` config.
OUR_METRIC = "charts/episodic_return"

CARTPOLE_BODY = """\
Three seeds of my from-scratch PPO on CartPole-v1, against CleanRL's published
benchmark runs pulled from the public `openrlbenchmark/cleanrl` project.

**Ours: 493.21 ± 2.61.  CleanRL: 490.04 ± 6.12** (mean of the last 100 episodes
per seed, ± std across seeds). The curves overlap for the whole run, not just at
the endpoint.
"""

LUNAR_BODY = """\
Two configurations, three seeds each, 1M steps. The reference is
**Stable-Baselines3**, not CleanRL — CleanRL's classic-control benchmark covers
CartPole-v1, Acrobot-v1 and MountainCar-v0 only, and never included LunarLander.
SB3's runs are on v2; ours are on v3, since v2 is deregistered in gymnasium 1.3.

| config | result |
|---|---|
| CleanRL defaults (4x128, gamma 0.99, lambda 0.95) | **-45.04 ± 24.28** |
| SB3-tuned (16x1024, mb 64, gamma 0.999, lambda 0.98) | **118.44 ± 9.23** |
| SB3 reference (v2) | 153.18 ± 28.35 |

**The same implementation, unchanged, spans -45 to +118 on hyperparameters
alone.** Seed variance also tightens by more than half.

The dominant term is almost certainly `gamma`. At 0.99 the effective horizon is
~100 steps; LunarLander episodes run to 1000 and the landing bonus arrives at the
very end, so the reward that actually defines the task gets discounted into
irrelevance. At 0.999 the horizon matches the episode length. The 32x larger
rollout contributes by reducing gradient variance.

Two honest observations:

- With defaults, return peaks near +40 around 450k and then **degrades** to -45.
  All three seeds decline, so it is the configuration, not seed noise.
- The tuned run tracks SB3 closely to ~650k, then plateaus near 115 while SB3
  continues to ~185. So the gap is not fully closed, and something beyond these
  five hyperparameters still separates the two.
"""


SAC_BODY = """\
Soft Actor-Critic (1812.05905): learned temperature, twin critics with EMA
targets, no V network. Written from the paper, not from a reference
implementation.

| Env | Ours | SB3 SAC |
|---|---|---|
| Pendulum-v1 | **-329.76 ± 9.77** | -335.13 ± 8.33 |
| LunarLanderContinuous-v3 | **279.08 ± 5.53** | 270.09 ± 4.62 |

Both match, and LunarLanderContinuous tracks the reference curve for the whole
run rather than only converging to the same endpoint.

Worth contrasting with the PPO results above: on discrete LunarLander, PPO with
CleanRL's defaults peaked near +40 and then degraded to -45, and even SB3-tuned
only reached +118. SAC clears +279 on the continuous variant. Different problem,
so not a like-for-like comparison — but it is the first configuration in this
repo that simply worked on the harder environment.

Two correctness traps specific to off-policy replay, both silent if wrong:

- The buffer stores `terminated` alone, never `terminated or truncated`.
  Pendulum-v1 never terminates — it only truncates at 200 steps — so conflating
  them would mark every transition terminal and cut bootstrapping everywhere.
- Under `AutoresetMode.SAME_STEP` the observation returned by `step()` on a done
  step is already the reset observation; the true successor is in
  `info["final_obs"]`. Storing the returned one fills the buffer with transitions
  that jump between episodes.

The references are SB3's: CleanRL's SAC benchmark covers MuJoCo only, and its
LunarLanderContinuous runs are v2 against our v3.
"""

METHOD_BODY = """\
## What this is

PPO written from scratch — GAE, rollout storage, clipped surrogate, value loss,
entropy bonus, grad clipping — with no reference implementation consulted while
writing it. The GAE was validated first against a fixed trajectory to 1e-5.

## Configuration

Matches CleanRL's `ppo.py` defaults: 4 envs x 128 steps, lr 2.5e-4 annealed
linearly to 0, gamma 0.99, GAE lambda 0.95, 4 epochs x 4 minibatches,
clip 0.2, value-loss clipping on, entropy coef 0.01, value coef 0.5,
max grad norm 0.5. Adam eps 1e-5.

## Honest caveats

- `losses/clipfrac` sits near 0 on CartPole and on the default-config
  LunarLander runs: the policy clip — PPO's defining mechanism — essentially
  never engages, because updates stay well inside the trust region. Agreement
  with a reference under those conditions is weaker evidence of a correct
  *clipped* objective than it looks.
- The SB3-tuned config is the first setting where the clip actually binds
  (clipfrac ~0.08), because 256 minibatches x 4 epochs moves the policy far
  enough from the behaviour policy to matter.
- The tuned run still ends ~35 points below the SB3 reference. Unexplained.
"""


def line(title, y, groupby="exp_name", range_y=None):
    """Mean line with a variance band, grouped so each config is its own series.

    groupby must be exp_name, not env_id: within one env the default and tuned
    configs would otherwise collapse into a single line.

    Band is stddev, not minmax. W&B aggregates across seeds on the RAW series,
    and raw per-episode return swings the full range of the task at every point
    (10-500 on CartPole), so a minmax band measures episode noise rather than
    seed disagreement and swamps the plot. stddev across seeds is the quantity
    actually of interest. smoothing_show_original=False drops the raw traces
    drawn behind the mean line, which are the other half of the mess.
    """
    return wr.LinePlot(
        x="global_step",
        y=y,
        title=title,
        groupby=groupby,
        groupby_aggfunc="mean",
        groupby_rangefunc="stddev",
        smoothing_factor=0.95,
        smoothing_type="exponential",
        smoothing_show_original=False,
        range_y=range_y,
        layout=wr.Layout(w=24, h=12),
    )


def diagnostics(title, y):
    """One metric per panel. Two on shared axes is unreadable: approx_kl and
    clipfrac differ by an order of magnitude, so the smaller flattens to zero.
    Reference runs don't log these at all and simply drop out.
    """
    return wr.LinePlot(
        x="global_step",
        y=[y],
        title=title,
        groupby="exp_name",
        groupby_aggfunc="mean",
        groupby_rangefunc="stddev",
        smoothing_factor=0.9,
        smoothing_type="exponential",
        smoothing_show_original=False,
        layout=wr.Layout(w=12, h=8),
    )


def ours(entity, project, env_id, name):
    return wr.Runset(
        entity=entity, project=project, name=name,
        filters=[Config("env_id") == env_id],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True)
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument(
        "--url",
        default=None,
        help="existing report URL to update in place; omit to create a new one. "
             "Updating keeps the URL the README links to.",
    )
    args = p.parse_args()

    TITLE = "PPO and SAC from scratch: 3 seeds vs CleanRL and SB3"
    DESC = ("From-scratch PPO on CartPole-v1 and LunarLander-v3, 3 seeds each with "
            "variance bands, against published CleanRL and SB3 baselines.")

    if args.url:
        # Rebuilding in place avoids leaving a trail of stale public reports,
        # each with a different URL, every time the panels are tweaked.
        report = wr.Report.from_url(args.url)
        report.title = TITLE
        report.description = DESC
    else:
        report = wr.Report(
            entity=args.entity,
            project=args.project,
            title=TITLE,
            description=DESC,
            width="fluid",
        )

    cartpole = ours(args.entity, args.project, "CartPole-v1", "CartPole-v1 (ours)")
    pendulum = ours(args.entity, args.project, "Pendulum-v1", "Pendulum-v1 (SAC)")
    llc = ours(args.entity, args.project, "LunarLanderContinuous-v3", "LunarLanderContinuous-v3 (SAC)")
    lunar = ours(args.entity, args.project, "LunarLander-v3", "LunarLander-v3 (ours, both configs)")

    report.blocks = [
        wr.MarkdownBlock(text=METHOD_BODY),
        wr.H1(text="CartPole-v1 — matches the CleanRL reference"),
        wr.MarkdownBlock(text=CARTPOLE_BODY),
        wr.PanelGrid(
            runsets=[cartpole],
            panels=[
                line("Episodic return — ours vs CleanRL", [OUR_METRIC], range_y=(0, 520)),
                diagnostics("approx_kl", "losses/approx_kl"),
                diagnostics("clipfrac — the clip never engages here", "losses/clipfrac"),
            ],
        ),
        wr.H1(text="LunarLander-v3 — hyperparameter sensitivity"),
        wr.MarkdownBlock(text=LUNAR_BODY),
        wr.PanelGrid(
            runsets=[lunar],
            panels=[
                line("Episodic return by config — ours vs SB3", [OUR_METRIC], range_y=(-300, 300)),
                diagnostics("approx_kl", "losses/approx_kl"),
                diagnostics("clipfrac — binds only in the tuned config", "losses/clipfrac"),
            ],
        ),
        wr.H1(text="SAC — matches SB3 on both continuous envs"),
        wr.MarkdownBlock(text=SAC_BODY),
        wr.H2(text="Pendulum-v1"),
        wr.PanelGrid(
            runsets=[pendulum],
            panels=[
                line("Episodic return — ours vs SB3 SAC", [OUR_METRIC], range_y=(-1600, 0)),
                diagnostics("alpha — autotuned temperature", "losses/alpha"),
            ],
        ),
        wr.H2(text="LunarLanderContinuous-v3"),
        wr.PanelGrid(
            runsets=[llc],
            panels=[
                line("Episodic return — ours vs SB3 SAC", [OUR_METRIC], range_y=(-300, 320)),
                diagnostics("alpha — autotuned temperature", "losses/alpha"),
            ],
        ),
    ]

    report.save()
    print("REPORT URL:", report.url)


if __name__ == "__main__":
    main()
