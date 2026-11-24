"""Plot our runs against a published reference, with variance bands.

Reads our runs from W&B and the cached reference curves from fixtures/reference/.
Writes a PNG per env to figures/.

Seeds log episodes at different global_steps, so they can't be averaged
pointwise. Everything is interpolated onto a common grid first — that's what
makes a band meaningful rather than an artifact of where episode boundaries
happened to fall.

Usage:
    python scripts/plot_curves.py --env CartPole-v1 --entity ENTITY
    python scripts/plot_curves.py --env LunarLander-v3 --entity ENTITY
"""

import argparse
import pathlib
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "fixtures" / "reference"
FIG_DIR = ROOT / "figures"
METRIC = "charts/episodic_return"
GRID_POINTS = 400

# Which cached references belong to which env: (file, label, colour).
# LunarLander maps to SB3's v2 runs because CleanRL never benchmarked it, and
# CleanRL's SAC/TD3 runs are MuJoCo-only, so SB3 is the continuous reference.
REFERENCES = {
    "CartPole-v1": [("cleanrl_ppo_CartPole-v1.npz", "CleanRL reference", "tab:gray")],
    "LunarLander-v3": [("sb3_ppo_LunarLander-v2.npz", "SB3 reference (v2)", "tab:gray")],
    "Pendulum-v1": [
        ("sb3_sac_Pendulum-v1.npz", "SB3 SAC reference", "tab:gray"),
        # zoo config differs from ours (10k warmup, gamma 0.98, 400x300)
        ("sb3_td3_Pendulum-v1.npz", "SB3 TD3 reference (zoo config)", "tab:brown"),
    ],
    "LunarLanderContinuous-v3": [
        ("sb3_sac_LunarLanderContinuous-v2.npz", "SB3 SAC reference (v2)", "tab:gray"),
        ("sb3_td3_LunarLanderContinuous-v2.npz", "SB3 TD3 reference (v2)", "tab:brown"),
    ],
}

# Our experiment variants: exp_name -> (legend label, colour)
VARIANTS = {
    "ppo": ("ours (CleanRL defaults)", "tab:blue"),
    "ppo_tuned": ("ours (SB3-tuned config)", "tab:green"),
    "ppo_tuned_no_vclip": ("ours (tuned, no value clip)", "tab:purple"),
    "ppo_tuned_const_lr": ("ours (tuned, constant 3e-4 LR)", "tab:olive"),
    "ppo_tuned_trunc_boot": ("ours (tuned, truncation bootstrap)", "tab:cyan"),
    "ppo_tuned_no_vclip_trunc_boot": ("ours (tuned, no value clip + trunc. bootstrap)", "tab:pink"),
    "sac": ("ours (SAC)", "tab:orange"),
    "td3": ("ours (TD3)", "tab:red"),
}


def smooth(y, window=21):
    """Centered moving average, edge-padded.

    mode="same" zero-pads, which drags the first and last half-windows toward
    zero and fakes a cliff at the end of a run.
    """
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y
    half = window // 2
    padded = np.pad(y, half, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[: len(y)]


def rolling100(curves):
    """Per-episode returns -> mean of the last <=100 episodes at each point.

    That's what SB3 logs (rollout/ep_rew_mean). Plotting our per-episode returns
    against it flatters us: theirs lags by construction, and on Pendulum, where
    100 episodes is the whole run, it's a running average of everything so far.
    Against an SB3 reference, ours are drawn on the same basis.
    """
    out = []
    for xs, ys in curves:
        order = np.argsort(xs, kind="stable")  # ties keep logged order
        xs, ys = np.asarray(xs)[order], np.asarray(ys)[order]
        c = np.cumsum(np.insert(ys, 0, 0.0))
        i = np.arange(1, len(ys) + 1)
        n = np.minimum(i, 100)
        out.append((xs, (c[i] - c[i - n]) / n))
    return out


def to_grid(curves, grid):
    rows = []
    for xs, ys in curves:
        if len(xs) < 2:
            continue
        order = np.argsort(xs)
        x = np.asarray(xs)[order]
        row = np.interp(grid, x, smooth(np.asarray(ys))[order])
        # np.interp holds the end values flat; a run that stopped early (SB3's
        # TD3 LunarLander runs end at 300k) must not look like it kept going.
        row[(grid < x[0]) | (grid > x[-1])] = np.nan
        rows.append(row)
    return np.vstack(rows) if rows else None


def load_reference(env_id):
    """-> list of (curves, label, colour), one per cached reference."""
    refs = []
    for fname, label, color in REFERENCES.get(env_id, []):
        path = REF_DIR / fname
        if not path.exists():
            print(f"  (reference {path.name} not cached — run fetch_reference.py)")
            continue
        data = np.load(path)
        seeds = sorted({k.rsplit("_", 1)[0] for k in data.files})
        refs.append(([(data[f"{s}_x"], data[f"{s}_y"]) for s in seeds], label, color))
    return refs


def load_ours(entity, project, env_id, exp_name):
    import wandb

    api = wandb.Api(timeout=60)
    runs = [
        r
        for r in api.runs(
            f"{entity}/{project}",
            filters={"config.env_id": env_id, "config.exp_name": exp_name},
        )
        if r.state == "finished"
    ]
    curves = []
    for run in runs:
        xs, ys = [], []
        for row in run.scan_history(keys=["global_step", METRIC]):
            if row.get(METRIC) is None:
                continue
            xs.append(row["global_step"])
            ys.append(row[METRIC])
        if xs:
            curves.append((np.asarray(xs), np.asarray(ys)))
    if curves:
        print(f"  {exp_name}: {len(curves)} seeds")
    return curves


def band(ax, grid, rows, color, label, lw=2):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns past a run's end
        mean, lo, hi = np.nanmean(rows, 0), np.nanmin(rows, 0), np.nanmax(rows, 0)
    # Only where every seed has data: seeds end at slightly different steps, and
    # a tail averaged over whichever seed ran longest makes a spurious jump.
    partial = np.isnan(rows).any(axis=0)
    mean[partial] = lo[partial] = hi[partial] = np.nan
    ax.plot(grid, mean, color=color, lw=lw, label=f"{label} (n={len(rows)})")
    ax.fill_between(grid, lo, hi, color=color, alpha=0.18, lw=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--entity", default=None)
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument("--out", default=None)
    p.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), default=None,
                   help="which of our exp_names to plot (default: all that exist)")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = load_reference(args.env)
    ours = {}
    if args.entity:
        for exp_name in args.variants or VARIANTS:
            c = load_ours(args.entity, args.project, args.env, exp_name)
            if c:
                ours[exp_name] = c

    all_curves = [c for curves, _, _ in refs for c in curves] + [
        c for cs in ours.values() for c in cs
    ]
    if not all_curves:
        raise SystemExit(f"nothing to plot for {args.env}")

    xs = [v for c in all_curves for v in (c[0].min(), c[0].max())]
    grid = np.linspace(min(xs), max(xs), GRID_POINTS)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for curves, label, color in refs:
        rows = to_grid(curves, grid)
        if rows is not None:
            band(ax, grid, rows, color, label)
    rolling = any(f.startswith("sb3_") for f, _, _ in REFERENCES.get(args.env, []))
    for exp_name, curves in ours.items():
        rows = to_grid(rolling100(curves) if rolling else curves, grid)
        if rows is not None:
            label, color = VARIANTS[exp_name]
            band(ax, grid, rows, color, label)

    ax.set_xlabel("global_step")
    ax.set_ylabel("episodic return" + (" (rolling 100-episode mean, as SB3 logs)" if rolling else ""))
    # Title follows what was actually plotted; hardcoding "PPO" mislabels the
    # SAC figures.
    algos = sorted({e.split("_")[0].upper() for e in ours} or {""})
    title = f"{'/'.join(a for a in algos if a)} on {args.env}".strip()
    if not refs:
        title += "  (no published reference)"
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    FIG_DIR.mkdir(exist_ok=True)
    out = pathlib.Path(args.out) if args.out else FIG_DIR / f"{args.env}.png"
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
