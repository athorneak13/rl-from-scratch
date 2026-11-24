"""Run the 3-seed sweep across envs, one W&B run per (env, seed).

Sequential on purpose: 4 envs x torch on CPU already saturates the machine, so
running seeds in parallel makes each slower without finishing sooner.

Usage:
    python scripts/sweep.py --dry-run                  # 20k steps, no W&B
    python scripts/sweep.py --envs CartPole-v1         # one env, 3 seeds, tracked
    python scripts/sweep.py                            # the full deliverable
    python scripts/sweep.py --tuned --ablation no_vclip --envs LunarLander-v3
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

# One change at a time on top of TUNED, to find what separates it from SB3's
# zoo run. TUNED inherits two CleanRL defaults that SB3's PPO doesn't use:
# value clipping (SB3's clip_range_vf defaults to None) and LR annealing (SB3
# uses a constant 3e-4). The value clip is ±clip_coef = ±0.2 in return units,
# which LunarLander's ~-200..300 returns make bind almost always (see ppo.py).
# Logged as exp_name=ppo_tuned_<name>.
ABLATIONS = {
    "no_vclip": dict(clip_vloss=False),
    "const_lr": dict(anneal_lr=False, lr=3e-4),
    # SB3 adds gamma * V(final obs) to the reward on time-limit truncation
    # rather than treating the cutoff as a terminal state.
    "trunc_boot": dict(bootstrap_truncation=True),
    # const_lr is left out: on its own it made things worse.
    "no_vclip_trunc_boot": dict(clip_vloss=False, bootstrap_truncation=True),
}


def run_one(env_id, seed, total_timesteps, track, project, entity, tuned=False, ablation=None):
    hparams = TUNED[env_id] if tuned else HPARAMS
    exp_name = "ppo_tuned" if tuned else "ppo"
    if ablation:
        hparams = dict(hparams, **ABLATIONS[ablation])
        exp_name = f"{exp_name}_{ablation}"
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
    p.add_argument(
        "--ablation",
        choices=sorted(ABLATIONS),
        help="apply one ABLATIONS override on top of the chosen config",
    )
    args = p.parse_args()

    track = not args.dry_run
    if args.tuned:
        missing = [e for e in args.envs if e not in TUNED]
        if missing:
            raise SystemExit(f"no tuned config for: {missing}")
    total = len(args.envs) * len(args.seeds)
    label = ("ppo_tuned" if args.tuned else "ppo") + (f"_{args.ablation}" if args.ablation else "")
    print(f"{total} runs ({label}): envs={args.envs} seeds={args.seeds} track={track}\n")

    for env_id in args.envs:
        budget = 20_000 if args.dry_run else BUDGETS.get(env_id, 500_000)
        for seed in args.seeds:
            print(f"[{env_id} seed={seed}] {budget:,} steps")
            run_one(env_id, seed, budget, track, args.project, args.entity,
                    tuned=args.tuned, ablation=args.ablation)


if __name__ == "__main__":
    main()
