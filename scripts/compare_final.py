"""Final return per seed, and the median across seeds, for each algorithm.

"Final return" is what train() returns: the mean of the last 100 training
episodes. It's recomputed here from the logged charts/episodic_return rather
than stored, so it works for any finished run already in W&B.

Watch the window on short runs. Pendulum-v1 at 20k steps is exactly 100
episodes, so "last 100" there is the whole run, random warmup included.

Usage:
    python scripts/compare_final.py --env Pendulum-v1
    python scripts/compare_final.py --env LunarLanderContinuous-v3 --algos sac td3
"""

import argparse

import numpy as np

METRIC = "charts/episodic_return"
WINDOW = 100


def finals(entity, project, env_id, exp_name):
    """-> {seed: mean of the last WINDOW episodic returns}, finished runs only."""
    import wandb

    api = wandb.Api(timeout=60)
    runs = api.runs(
        f"{entity}/{project}",
        filters={"config.env_id": env_id, "config.exp_name": exp_name, "state": "finished"},
    )
    out = {}
    for run in runs:
        rows = [r for r in run.scan_history(keys=["global_step", METRIC]) if r.get(METRIC) is not None]
        rows.sort(key=lambda r: r["global_step"])
        ys = [r[METRIC] for r in rows[-WINDOW:]]
        if not ys:
            continue
        seed = run.config.get("seed")
        if seed in out:
            print(f"  warning: {exp_name} seed {seed} has more than one finished run; using {run.name}")
        out[seed] = (float(np.mean(ys)), len(rows))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--algos", nargs="+", default=["sac", "td3"])
    p.add_argument("--entity", default="adamthorne91-personal")
    p.add_argument("--project", default="ppo-from-scratch")
    args = p.parse_args()

    print(f"{args.env}: mean of last {WINDOW} episodes per seed\n")
    medians = {}
    for algo in args.algos:
        per_seed = finals(args.entity, args.project, args.env, algo)
        if not per_seed:
            print(f"{algo:>6}: no finished runs")
            continue
        vals = np.array([v for v, _ in per_seed.values()])
        seeds = "  ".join(f"s{s}={v:8.2f} ({n} ep)" for s, (v, n) in sorted(per_seed.items()))
        print(f"{algo:>6}: {seeds}")
        print(f"        median {np.median(vals):8.2f}   mean {vals.mean():8.2f} ± {vals.std():.2f} (std, ddof=0 as in README)   n={len(vals)}")
        if any(n <= WINDOW for _, n in per_seed.values()):
            print(f"        note: some runs have <= {WINDOW} episodes, so the window is the whole run")
        medians[algo] = np.median(vals)

    if len(medians) == 2:
        (a, ma), (b, mb) = medians.items()
        print(f"\nmedian {b} - median {a} = {mb - ma:+.2f}")


if __name__ == "__main__":
    main()
