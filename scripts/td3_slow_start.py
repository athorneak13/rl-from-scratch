"""Why does TD3 start slower than SAC on Pendulum-v1?

Two measurements and one intervention, all at the sweep config (20k steps,
learning_starts=1000, 3 seeds), recorded without changing td3.py or sac.py:

1. How often the action sits at the torque limit (|a| >= 1.9), TD3 vs SAC.
2. How often the actor's pre-tanh value is past ±3, where tanh's slope is <0.01.
3. The intervention: train with td3's pretanh_penalty (an L2 penalty on the
   pre-tanh value in the actor loss) at several strengths. If deep saturation
   caused the slow start, removing it should speed the start up.

Writes results/td3_slow_start.json and figures/td3_slow_start.png.

Usage:
    python scripts/td3_slow_start.py            # run everything (~20 min on CPU)
    python scripts/td3_slow_start.py --plot     # replot from the saved json
"""

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import sac  # noqa: E402
import td3  # noqa: E402
from sweep_sac import HPARAMS as SAC_HP  # noqa: E402
from sweep_td3 import HPARAMS as TD3_HP  # noqa: E402

ENV_ID = "Pendulum-v1"
STEPS = 20_000
SEEDS = (1, 2, 3)
PENALTIES = (0.01, 0.1, 1.0)
BIN = 500
OUT_JSON = ROOT / "results" / "td3_slow_start.json"
OUT_FIG = ROOT / "figures" / "td3_slow_start.png"


def run(mod, hparams, seed):
    """-> dict with per-step |action|, per-acting-step |pre-tanh| (TD3 only),
    episode returns and their end steps, and the final return."""
    actions, pre, rets, ends = [], [], [], []

    orig_make = mod.make_envs

    def make(*a, **k):
        envs = orig_make(*a, **k)
        step = envs.step

        def rec(action):
            actions.append(float(np.abs(np.asarray(action)).max()))
            return step(action)

        envs.step = rec
        return envs

    orig_actor = getattr(mod, "Actor", None)
    if mod is td3:
        class Hooked(orig_actor):
            def __init__(self, envs):
                super().__init__(envs)
                # Acting calls are a batch of 1; training and target calls aren't.
                self.actor_net[-1].register_forward_hook(
                    lambda m, i, o: pre.append(float(i[0].detach().abs().max()))
                    if i[0].shape[0] == 1 else None)
        mod.Actor = Hooked

    def logger(m):
        if "charts/episodic_return" in m:
            rets.append(m["charts/episodic_return"])
            ends.append(m["global_step"])

    mod.make_envs = make
    try:
        _, final = mod.train(env_id=ENV_ID, seed=seed, total_timesteps=STEPS, logger=logger, **hparams)
    finally:
        mod.make_envs = orig_make
        if orig_actor is not None:
            mod.Actor = orig_actor
    return dict(actions=actions, pre=pre, returns=rets, ends=ends, final=final)


def run_all():
    variants = {"td3": (td3, TD3_HP[ENV_ID]), "sac": (sac, SAC_HP[ENV_ID])}
    for p in PENALTIES:
        variants[f"td3_penalty_{p}"] = (td3, dict(TD3_HP[ENV_ID], pretanh_penalty=p))
    out = {}
    for name, (mod, hp) in variants.items():
        for seed in SEEDS:
            r = run(mod, hp, seed)
            a = np.array(r["actions"])
            x = np.array(r["pre"])
            out[f"{name}/{seed}"] = dict(
                final=r["final"],
                returns=r["returns"],
                ends=r["ends"],
                # fraction of actions at the torque limit, per BIN steps
                at_limit=[float((a[i:i + BIN] >= 1.9).mean()) for i in range(0, STEPS, BIN)],
                # fraction of pre-tanh values past ±3, per BIN acting steps
                # (acting starts at learning_starts, so index 0 is step 1000)
                deep_tail=[float((x[i:i + BIN] > 3).mean()) for i in range(0, len(x), BIN)],
            )
            print(f"{name:20s} seed {seed}: final {r['final']:8.2f}", flush=True)
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(out))
    return out


def summarize(out):
    print(f"\n{'variant':20s} {'median final':>12s} {'at limit 1k-5k':>15s} "
          f"{'past ±3 2k-5k':>14s} {'eps 6-25':>9s} {'eps 41-100':>11s}")
    names = sorted({k.split("/")[0] for k in out}, key=lambda n: (n != "sac", n != "td3", n))
    for name in names:
        rs = [out[f"{name}/{s}"] for s in SEEDS]
        finals = [r["final"] for r in rs]
        lim = np.mean([np.mean(r["at_limit"][2:10]) for r in rs])
        deep = np.mean([np.mean(r["deep_tail"][2:8]) for r in rs]) if rs[0]["deep_tail"] else float("nan")
        early = np.mean([np.mean(r["returns"][5:25]) for r in rs])
        late = np.mean([np.mean(r["returns"][40:]) for r in rs])
        print(f"{name:20s} {np.median(finals):12.1f} {lim:15.0%} {deep:14.0%} {early:9.0f} {late:11.0f}")


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(0, STEPS, BIN) + BIN / 2
    for name, label, color in (("td3", "TD3", "tab:red"), ("sac", "SAC", "tab:orange")):
        rows = np.array([out[f"{name}/{s}"]["at_limit"] for s in SEEDS])
        ax1.plot(x, rows.mean(0), color=color, lw=2, label=label)
        ax1.fill_between(x, rows.min(0), rows.max(0), color=color, alpha=0.18, lw=0)
    ax1.axvspan(0, 1000, color="0.85", lw=0)
    ax1.text(500, 0.95, "random\nwarmup", ha="center", va="top", fontsize=8, color="0.35")
    ax1.set_xlim(0, 10_000)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("global_step")
    ax1.set_ylabel("fraction of actions at torque limit")
    ax1.set_title("TD3's actor pins to the torque limit after warmup")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.3)

    series = [("sac", "SAC", "tab:orange"), ("td3", "TD3", "tab:red")] + [
        (f"td3_penalty_{p}", f"TD3 + pre-tanh penalty {p}", c)
        for p, c in zip(PENALTIES, ("tab:purple", "tab:blue", "tab:gray"))]
    for name, label, color in series:
        rows = np.array([out[f"{name}/{s}"]["returns"] for s in SEEDS])
        ends = np.array(out[f"{name}/{SEEDS[0]}"]["ends"])
        ax2.plot(ends, rows.mean(0), color=color, lw=2 if name in ("td3", "sac") else 1.3,
                 label=label)
    ax2.set_xlim(0, 10_000)
    ax2.set_xlabel("global_step")
    ax2.set_ylabel("episodic return (mean of 3 seeds)")
    ax2.set_title("Removing the saturation doesn't speed TD3 up")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    print(f"-> {OUT_FIG}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="replot from the saved json")
    args = p.parse_args()
    out = json.loads(OUT_JSON.read_text()) if args.plot else run_all()
    summarize(out)
    plot(out)


if __name__ == "__main__":
    main()
