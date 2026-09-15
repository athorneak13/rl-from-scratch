"""Run the 3-seed sweep across envs, one W&B run per (env, seed).

Sequential on purpose: 4 envs x torch on CPU already saturates the machine, so
running seeds in parallel makes each slower without finishing sooner.

Usage:
    python scripts/sweep.py --dry-run                  # 20k steps, no W&B
    python scripts/sweep.py --envs CartPole-v1         # one env, 3 seeds, tracked
    python scripts/sweep.py                            # the full deliverable
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ppo import train  # noqa: E402
from wandb_logger import make_logger  # noqa: E402

# CartPole solves well inside 500k. LunarLander needs a bigger budget to reach
# the ~200 range CleanRL reports.
BUDGETS = {
    "CartPole-v1": 500_000,
    "LunarLander-v3": 1_000_000,
}
DEFAULT_ENVS = ("CartPole-v1", "LunarLander-v3")
DEFAULT_SEEDS = (1, 2, 3)

HPARAMS = dict(
    num_envs=4,
    num_steps=128,
    lr=2.5e-4,
    anneal_lr=True,
    gamma=0.99,
    gae_lambda=0.95,
    update_epochs=4,
    num_minibatches=4,
    clip_coef=0.2,
    clip_vloss=True,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
)

# rl-baselines3-zoo's tuned LunarLander config (hyperparams/ppo.yml). The
# differences that matter: gamma 0.999 rather than 0.99 -- LunarLander episodes
# run to 1000 steps and the landing bonus lands at the very end, so a ~100-step
# effective horizon discounts away the reward that defines the task -- and a
# 16x1024 rollout rather than 4x128. num_minibatches=256 reproduces their
# batch_size=64 over a 16384-row batch.
TUNED = {
    "LunarLander-v3": dict(
        HPARAMS,
        num_envs=16,
        num_steps=1024,
        num_minibatches=256,
        gamma=0.999,
        gae_lambda=0.98,
    ),
}


def run_one(env_id, seed, total_timesteps, track, project, entity, tuned=False):
    hparams = TUNED[env_id] if tuned else HPARAMS
    exp_name = "ppo_tuned" if tuned else "ppo"
    config = dict(hparams, env_id=env_id, seed=seed, total_timesteps=total_timesteps)
    logger = make_logger(
        track, env_id=env_id, seed=seed, config=config, project=project,
        entity=entity, exp_name=exp_name,
    )
    started = time.time()
    try:
        result = train(
            env_id=env_id,
            seed=seed,
            total_timesteps=total_timesteps,
            logger=logger,
            **hparams,
        )
    finally:
        url = getattr(logger, "url", None)
        logger.close()
    elapsed = time.time() - started
    print(f"  done in {elapsed/60:.1f} min" + (f"  {url}" if url else ""))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=list(DEFAULT_ENVS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--project", default="ppo-from-scratch")
    p.add_argument("--entity", default="adamthorne91-personal")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="20k steps per run with no W&B, to check the wiring end to end",
    )
    p.add_argument(
        "--tuned",
        action="store_true",
        help="use the rl-baselines3-zoo tuned config; logs as exp_name=ppo_tuned",
    )
    args = p.parse_args()

    track = not args.dry_run
    if args.tuned:
        missing = [e for e in args.envs if e not in TUNED]
        if missing:
            raise SystemExit(f"no tuned config for: {missing}")
    total = len(args.envs) * len(args.seeds)
    label = "ppo_tuned" if args.tuned else "ppo"
    print(f"{total} runs ({label}): envs={args.envs} seeds={args.seeds} track={track}\n")

    for env_id in args.envs:
        budget = 20_000 if args.dry_run else BUDGETS.get(env_id, 500_000)
        for seed in args.seeds:
            print(f"[{env_id} seed={seed}] {budget:,} steps")
            run_one(env_id, seed, budget, track, args.project, args.entity, tuned=args.tuned)


if __name__ == "__main__":
    main()
