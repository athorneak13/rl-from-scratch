"""Run the TD3 3-seed sweep, one W&B run per (env, seed).

Mirrors sweep_sac.py rather than sharing an --algo dispatch, for the same reason
sweep_sac.py gives: each sweep reads top to bottom. The cost is that seed/budget/
logger wiring is now in three files: change them together.

Hyperparameters shared with SAC are copied from sweep_sac.HPARAMS, not imported,
so a SAC retune can't silently change a TD3 run. If you change a shared value
there, change it here too, or the comparison is no longer like-for-like.

Usage:
    python scripts/sweep_td3.py --dry-run                # 2k steps, no W&B
    python scripts/sweep_td3.py --envs Pendulum-v1       # one env, 3 seeds
    python scripts/sweep_td3.py                          # the full sweep
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from td3 import train  # noqa: E402
from wandb_logger import make_logger  # noqa: E402

# Same budgets as sweep_sac.py.
BUDGETS = {
    "Pendulum-v1": 20_000,
    "LunarLanderContinuous-v3": 500_000,
}
DEFAULT_ENVS = ("Pendulum-v1", "LunarLanderContinuous-v3")
DEFAULT_SEEDS = (1, 2, 3)

# Shared with SAC: sweep_sac.BASE minus target_network_frequency and autotune,
# which have no TD3 meaning. TD3-only: the three noise terms, at the paper's
# values, in units of action_scale (see td3.py).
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
    exploration_noise=0.1,
    policy_noise=0.2,
    noise_clip=0.5,
)

# Per-env overrides copied from sweep_sac.HPARAMS.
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
        project=project, entity=entity, exp_name="td3",
    )
    started = time.time()
    try:
        _, final = train(env_id=env_id, seed=seed, total_timesteps=total_timesteps,
                         logger=logger, **hparams)
    finally:
        url = getattr(logger, "url", None)
        logger.close()
    print(f"  final (mean of last 100 episodes): {final:.2f}")
    print(f"  done in {(time.time()-started)/60:.1f} min" + (f"  {url}" if url else ""))
    return final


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
    print(f"{len(args.envs)*len(args.seeds)} runs (td3): envs={args.envs} "
          f"seeds={args.seeds} track={track}\n")

    for env_id in args.envs:
        budget = 2_000 if args.dry_run else BUDGETS[env_id]
        for seed in args.seeds:
            print(f"[{env_id} seed={seed}] {budget:,} steps")
            run_one(env_id, seed, budget, track, args.project, args.entity)


if __name__ == "__main__":
    main()
