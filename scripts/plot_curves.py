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

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "fixtures" / "reference"
FIG_DIR = ROOT / "figures"
METRIC = "charts/episodic_return"
GRID_POINTS = 400

# Which cached reference belongs to which env, and what to call it.
# LunarLander maps to SB3's v2 runs because CleanRL never benchmarked it.
REFERENCES = {
    "CartPole-v1": ("cleanrl_ppo_CartPole-v1.npz", "CleanRL reference"),
    "LunarLander-v3": ("sb3_ppo_LunarLander-v2.npz", "SB3 reference (v2)"),
    "Pendulum-v1": ("sb3_sac_Pendulum-v1.npz", "SB3 SAC reference"),
    "LunarLanderContinuous-v3": (
        "sb3_sac_LunarLanderContinuous-v2.npz",
        "SB3 SAC reference (v2)",
    ),
}

# Our experiment variants: exp_name -> (legend label, colour)
VARIANTS = {
    "ppo": ("ours (CleanRL defaults)", "tab:blue"),
    "ppo_tuned": ("ours (SB3-tuned config)", "tab:green"),
    "sac": ("ours (SAC)", "tab:orange"),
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


def to_grid(curves, grid):
    rows = []
    for xs, ys in curves:
        if len(xs) < 2:
            continue
        order = np.argsort(xs)
        rows.append(np.interp(grid, np.asarray(xs)[order], smooth(np.asarray(ys))[order]))
    return np.vstack(rows) if rows else None


def load_reference(env_id):
    entry = REFERENCES.get(env_id)
    if not entry:
        return None, None
    path = REF_DIR / entry[0]
    if not path.exists():
        print(f"  (reference {path.name} not cached — run fetch_reference.py)")
        return None, None
    data = np.load(path)
    seeds = sorted({k.rsplit("_", 1)[0] for k in data.files})
    return [(data[f"{s}_x"], data[f"{s}_y"]) for s in seeds], entry[1]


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
    ax.plot(grid, rows.mean(axis=0), color=color, lw=lw, label=f"{label} (n={len(rows)})")
    ax.fill_between(grid, rows.min(axis=0), rows.max(axis=0), color=color, alpha=0.18, lw=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--entity", default=None)
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref, ref_label = load_reference(args.env)
    ours = {}
    if args.entity:
        for exp_name in VARIANTS:
            c = load_ours(args.entity, args.project, args.env, exp_name)
            if c:
                ours[exp_name] = c

    all_curves = list(ref or []) + [c for cs in ours.values() for c in cs]
    if not all_curves:
        raise SystemExit(f"nothing to plot for {args.env}")

    xs = [v for c in all_curves for v in (c[0].min(), c[0].max())]
    grid = np.linspace(min(xs), max(xs), GRID_POINTS)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if ref:
        rows = to_grid(ref, grid)
        if rows is not None:
            band(ax, grid, rows, "tab:gray", ref_label)
    for exp_name, curves in ours.items():
        rows = to_grid(curves, grid)
        if rows is not None:
            label, color = VARIANTS[exp_name]
            band(ax, grid, rows, color, label)

    ax.set_xlabel("global_step")
    ax.set_ylabel("episodic return")
    # Title follows what was actually plotted; hardcoding "PPO" mislabels the
    # SAC figures.
    algos = sorted({e.split("_")[0].upper() for e in ours} or {""})
    title = f"{'/'.join(a for a in algos if a)} on {args.env}".strip()
    if not ref:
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
