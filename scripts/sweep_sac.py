"""Run the SAC 3-seed sweep, one W&B run per (env, seed).

Deliberately separate from sweep.py rather than sharing an --algo dispatch.
The cost is that the seed/budget/logger wiring is duplicated: if you change how
runs are named or seeded, change both files.

Usage:
    python scripts/sweep_sac.py --dry-run                # 2k steps, no W&B
    python scripts/sweep_sac.py --envs Pendulum-v1       # one env, 3 seeds
    python scripts/sweep_sac.py                          # the full sweep
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sac import train  # noqa: E402
from wandb_logger import make_logger  # noqa: E402

# rl-baselines3-zoo hyperparams/sac.yml. Pendulum uses SB3 defaults apart from
# the learning rate; LunarLanderContinuous is tuned, including net_arch [400,300]
# rather than PPO's 64x64.
BUDGETS = {
    "Pendulum-v1": 20_000,
    "LunarLanderContinuous-v3": 500_000,
}
DEFAULT_ENVS = ("Pendulum-v1", "LunarLanderContinuous-v3")
DEFAULT_SEEDS = (1, 2, 3)

BASE = dict(
    buffer_size=1_000_000,
    batch_size=256,
    learning_starts=10_000,
    q_lr=1e-3,
    policy_lr=1e-3,
    gamma=0.99,
    tau=0.005,
    train_freq=1,
    gradient_steps=1,
    policy_frequency=2,
    target_network_frequency=1,
    autotune=True,
)

HPARAMS = {
    "Pendulum-v1": dict(
        BASE,
        # 20k total steps, so the default 10k warmup would waste half the run.
        learning_starts=1_000,
    ),
    "LunarLanderContinuous-v3": dict(
        BASE,
        q_lr=7.3e-4,
        policy_lr=7.3e-4,
        tau=0.01,
    ),
}


def run_one(env_id, seed, total_timesteps, track, project, entity):
    hparams = HPARAMS[env_id]
    config = dict(hparams, env_id=env_id, seed=seed, total_timesteps=total_timesteps)
    logger = make_logger(
        track, env_id=env_id, seed=seed, config=config,
        project=project, entity=entity, exp_name="sac",
    )
    started = time.time()
    try:
        result = train(env_id=env_id, seed=seed, total_timesteps=total_timesteps,
                       logger=logger, **hparams)
    finally:
        url = getattr(logger, "url", None)
        logger.close()
    print(f"  done in {(time.time()-started)/60:.1f} min" + (f"  {url}" if url else ""))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=list(DEFAULT_ENVS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument("--entity", default="adamthorne91-personal")
    p.add_argument("--dry-run", action="store_true",
                   help="2k steps per run with no W&B, to check the wiring")
    args = p.parse_args()

    unknown = [e for e in args.envs if e not in HPARAMS]
    if unknown:
        raise SystemExit(f"no hyperparameters for: {unknown}")

    track = not args.dry_run
    print(f"{len(args.envs)*len(args.seeds)} runs (sac): envs={args.envs} "
          f"seeds={args.seeds} track={track}\n")

    for env_id in args.envs:
        budget = 2_000 if args.dry_run else BUDGETS[env_id]
        for seed in args.seeds:
            print(f"[{env_id} seed={seed}] {budget:,} steps")
            run_one(env_id, seed, budget, track, args.project, args.entity)


if __name__ == "__main__":
    main()
