"""The README's hero figure: every algorithm against its published reference.

One panel per environment, same curve style as plot_curves.py (mean of seeds,
min-max band). Legend labels carry the headline numbers, so the figure reads
on its own when shared without the README.

Numbers are computed here, not typed in:
- ours: mean of the last 100 training episodes per seed (what train()
  returns), then mean ± std across seeds.
- references: mean of the last REF_WINDOW logged points per seed. CleanRL logs
  per-episode returns, so 100 points is the same window as ours. SB3 logs
  rollout/ep_rew_mean, already a rolling 100-episode mean; the windows below are
  the ones behind the README's tables.

Curves are drawn on the reference's basis. Against SB3, our per-episode returns
are turned into the same rolling 100-episode mean SB3 logs; otherwise SB3's
curve lags by construction (on Pendulum, 100 episodes is the whole run, so it's
a running average of everything so far) and ours look better than they are.

Usage:
    python scripts/make_hero.py --entity adamthorne91-personal
"""

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from plot_curves import GRID_POINTS, REF_DIR, band, load_ours, rolling100, to_grid  # noqa: E402

OUT = ROOT / "figures" / "hero.png"

REF_WINDOW = {
    "cleanrl_ppo_CartPole-v1.npz": 100,
    "sb3_ppo_LunarLander-v2.npz": 20,
    "sb3_sac_Pendulum-v1.npz": 10,
    "sb3_sac_LunarLanderContinuous-v2.npz": 20,
    "sb3_td3_LunarLanderContinuous-v2.npz": 20,
}

# env -> (panel title, rolling?, [(ref file, label, colour)], [(exp_name, label, colour)])
# rolling=True draws ours as a rolling 100-episode mean, matching SB3's ep_rew_mean.
PANELS = [
    ("CartPole-v1", "PPO on CartPole-v1", False,
     [("cleanrl_ppo_CartPole-v1.npz", "CleanRL PPO", "tab:gray")],
     [("ppo", "PPO (ours)", "tab:blue")]),
    ("LunarLander-v3", "PPO on LunarLander-v3", True,
     [("sb3_ppo_LunarLander-v2.npz", "SB3 PPO (v2)", "tab:gray")],
     [("ppo_tuned", "PPO, SB3-tuned (ours)", "tab:green")]),
    ("Pendulum-v1", "SAC and TD3 on Pendulum-v1", True,
     [("sb3_sac_Pendulum-v1.npz", "SB3 SAC", "tab:gray")],
     [("sac", "SAC (ours)", "tab:orange"), ("td3", "TD3 (ours)", "tab:red")]),
    ("LunarLanderContinuous-v3", "SAC and TD3 on LunarLanderContinuous-v3", True,
     [("sb3_sac_LunarLanderContinuous-v2.npz", "SB3 SAC (v2)", "tab:gray"),
      ("sb3_td3_LunarLanderContinuous-v2.npz", "SB3 TD3 (v2, 300k)", "tab:brown")],
     [("sac", "SAC (ours)", "tab:orange"), ("td3", "TD3 (ours)", "tab:red")]),
]


def load_ref(fname):
    data = np.load(REF_DIR / fname)
    seeds = sorted({k.rsplit("_", 1)[0] for k in data.files})
    curves = [(data[f"{s}_x"], data[f"{s}_y"]) for s in seeds]
    finals = np.array([y[-REF_WINDOW[fname]:].mean() for _, y in curves])
    return curves, finals


def ours_finals(curves):
    # Stable sort so episodes ending on the same step keep their logged order,
    # matching compare_final.py.
    return np.array([np.asarray(ys)[np.argsort(xs, kind="stable")][-100:].mean()
                     for xs, ys in curves])


def fmt(finals):
    return f"{finals.mean():.0f} ± {finals.std():.0f}, n={len(finals)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True)
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, (env_id, title, rolling, refs, ours) in zip(axes.flat, PANELS):
        series = []
        for fname, label, color in refs:
            curves, finals = load_ref(fname)
            series.append((curves, f"{label}: {fmt(finals)}", color))
        for exp_name, label, color in ours:
            curves = load_ours(args.entity, args.project, env_id, exp_name)
            drawn = rolling100(curves) if rolling else curves
            series.append((drawn, f"{label}: {fmt(ours_finals(curves))}", color))

        xs = [v for curves, _, _ in series for c in curves for v in (c[0].min(), c[0].max())]
        grid = np.linspace(min(xs), max(xs), GRID_POINTS)
        for curves, label, color in series:
            rows = to_grid(curves, grid)
            if rows is not None:
                band(ax, grid, rows, color, label)
        # band() appends "(n=...)"; the numbers already say n, so drop it.
        for line in ax.get_lines():
            line.set_label(line.get_label().rsplit(" (n=", 1)[0])
        ax.set_title(title + ("  (rolling 100-episode mean)" if rolling else ""), fontsize=10.5)
        ax.set_xlabel("global_step")
        ax.set_ylabel("episodic return")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=False, fontsize=8.5)

    fig.suptitle("PPO, SAC and TD3 from scratch vs published CleanRL and SB3 runs "
                 "(mean of seeds, min–max band; legend: final return mean ± std)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
