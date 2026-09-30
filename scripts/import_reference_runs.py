"""Re-log cached reference curves as runs in our own W&B project.

Why: a report can only chart runsets the viewer's API key can read, and an
org-managed key is blocked from reading other entities' projects — so pointing a
runset at openrlbenchmark/cleanrl fails at save time. Re-logging the cached
curves into our own project makes the overlay native and interactive.

These runs are other people's published results, not ours. They are labelled
`exp_name=cleanrl_reference` / `sb3_reference`, tagged `reference`, and carry
the source project in their config so nothing can be mistaken for our own work.

Run scripts/fetch_reference.py first. Idempotent: deletes previous imports.

Usage:
    python scripts/import_reference_runs.py --entity adamthorne91-personal
"""

import argparse
import pathlib

import numpy as np
import wandb

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "fixtures" / "reference"
METRIC = "charts/episodic_return"

# cached file -> (exp_name, env_id to file it under, source description)
IMPORTS = {
    "cleanrl_ppo_CartPole-v1.npz": (
        "cleanrl_reference",
        "CartPole-v1",
        "openrlbenchmark/cleanrl ppo CartPole-v1",
    ),
    "sb3_ppo_LunarLander-v2.npz": (
        "sb3_reference",
        "LunarLander-v3",  # filed under v3 so it shares a panel with our runs
        "openrlbenchmark/sb3 ppo LunarLander-v2",
    ),
    "sb3_sac_Pendulum-v1.npz": (
        "sb3_sac_reference",
        "Pendulum-v1",
        "openrlbenchmark/sb3 sac Pendulum-v1",
    ),
    "sb3_sac_LunarLanderContinuous-v2.npz": (
        "sb3_sac_reference",
        "LunarLanderContinuous-v3",
        "openrlbenchmark/sb3 sac LunarLanderContinuous-v2",
    ),
    "sb3_td3_Pendulum-v1.npz": (
        "sb3_td3_reference",
        "Pendulum-v1",
        "openrlbenchmark/sb3 td3 Pendulum-v1 (zoo config: 10k warmup, gamma 0.98, 400x300)",
    ),
    "sb3_td3_LunarLanderContinuous-v2.npz": (
        "sb3_td3_reference",
        "LunarLanderContinuous-v3",
        "openrlbenchmark/sb3 td3 LunarLanderContinuous-v2 (300k steps)",
    ),
}


def clear_previous(entity, project):
    api = wandb.Api(timeout=60)
    try:
        runs = list(api.runs(f"{entity}/{project}"))
    except Exception as exc:
        print(f"  (couldn't list existing runs: {exc})")
        return
    for r in runs:
        if r.config.get("exp_name", "").endswith("_reference"):
            print(f"  deleting previous import: {r.name}")
            r.delete()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True)
    p.add_argument("--project", default="ppo-from-scratch")
    args = p.parse_args()

    clear_previous(args.entity, args.project)

    for fname, (exp_name, env_id, source) in IMPORTS.items():
        path = REF_DIR / fname
        if not path.exists():
            print(f"{fname}: not cached, skipping (run fetch_reference.py)")
            continue
        data = np.load(path)
        seeds = sorted({k.rsplit("_", 1)[0] for k in data.files})
        for i, s in enumerate(seeds):
            xs, ys = data[f"{s}_x"], data[f"{s}_y"]
            run = wandb.init(
                entity=args.entity,
                project=args.project,
                name=f"{env_id}__{exp_name}__{i}",
                group=env_id,
                job_type=exp_name,
                tags=["reference", exp_name],
                config={
                    "env_id": env_id,
                    "exp_name": exp_name,
                    "seed": i,
                    "source": source,
                    "note": "published third-party result, re-logged for comparison",
                },
                reinit=True,
                settings=wandb.Settings(silent=True),
            )
            run.define_metric("global_step")
            run.define_metric("*", step_metric="global_step")
            for x, y in zip(xs, ys):
                run.log({METRIC: float(y), "global_step": int(x)})
            run.finish()
            print(f"  {exp_name} seed {i}: {len(xs)} points -> {run.url}")


if __name__ == "__main__":
    main()
