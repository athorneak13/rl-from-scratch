"""Pull CleanRL's published PPO curves from the public openrlbenchmark project.

Uses W&B's *unauthenticated* GraphQL endpoint on purpose. The wandb Python API
requires an API key, and an org-managed key can be blocked from reading external
projects entirely -- but openrlbenchmark/cleanrl is world-readable
(access: USER_READ), so no credentials are needed or used here.

Caches curves under fixtures/reference/ so comparisons are reproducible offline.
No CleanRL source is read or vendored; this reads only their logged metrics.

Usage:
    python scripts/fetch_reference.py --survey
    python scripts/fetch_reference.py CartPole-v1
"""

import argparse
import json
import pathlib
import urllib.request

import numpy as np

ENDPOINT = "https://api.wandb.ai/graphql"
ENTITY = "openrlbenchmark"
PROJECT = "cleanrl"
EXP_NAME = "ppo"
METRIC = "charts/episodic_return"
OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "reference"

CLASSIC_CONTROL = [
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0",
    "LunarLander-v2",
    "LunarLander-v3",
]

# Projects under openrlbenchmark don't share a schema: the env id lives under a
# different config key in each, and they log return under different metric names.
# CleanRL never benchmarked LunarLander; SB3 did, so that's the only published
# PPO reference for it.
SOURCES = {
    "cleanrl": dict(
        project="cleanrl",
        env_key="env_id",
        algo_key="exp_name",
        algo="ppo",
        metric="charts/episodic_return",
        label="CleanRL",
    ),
    "sb3": dict(
        project="sb3",
        env_key="env",
        algo_key="algo",
        algo="ppo",
        metric="rollout/ep_rew_mean",
        label="SB3",
    ),
    # CleanRL's SAC runs are MuJoCo-only (Hopper/HalfCheetah/Walker2d), so SB3
    # is the only published reference for the continuous classic-control envs.
    "sb3_sac": dict(
        project="sb3",
        env_key="env",
        algo_key="algo",
        algo="sac",
        metric="rollout/ep_rew_mean",
        label="SB3 SAC",
    ),
    # Same story for TD3: CleanRL's runs cover MuJoCo envs only (checked
    # 2026-09-29, 63 runs, none on Pendulum or LunarLanderContinuous).
    "sb3_td3": dict(
        project="sb3",
        env_key="env",
        algo_key="algo",
        algo="td3",
        metric="rollout/ep_rew_mean",
        label="SB3 TD3",
    ),
}


def gql(query, variables=None):
    """POST a GraphQL query with no auth headers."""
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read())
    if payload.get("errors"):
        raise RuntimeError(f"GraphQL errors: {payload['errors']}")
    return payload["data"]


def _cfg_value(config, key):
    """W&B stores config as {key: {"value": v, "desc": ...}}."""
    entry = config.get(key)
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


RUNS_QUERY = """
query Runs($entity: String!, $project: String!, $filters: JSONString!, $first: Int!) {
  project(entityName: $entity, name: $project) {
    runs(first: $first, filters: $filters) {
      totalCount
      edges { node { name displayName state config } }
    }
  }
}
"""

HISTORY_QUERY = """
query History($entity: String!, $project: String!, $run: String!, $specs: [JSONString!]!) {
  project(entityName: $entity, name: $project) {
    run(name: $run) { sampledHistory(specs: $specs) }
  }
}
"""
SAMPLES = 2000


def list_runs(env_id, first=200):
    filters = json.dumps({"config.exp_name": EXP_NAME, "config.env_id": env_id})
    data = gql(
        RUNS_QUERY,
        {
            "entity": ENTITY,
            "project": PROJECT,
            "filters": filters,
            "first": first,
        },
    )
    runs = data["project"]["runs"]
    out = []
    for edge in runs["edges"]:
        node = edge["node"]
        config = json.loads(node["config"]) if isinstance(node["config"], str) else node["config"]
        out.append(
            {
                "id": node["name"],
                "name": node["displayName"],
                "state": node["state"],
                "seed": _cfg_value(config, "seed"),
                "total_timesteps": _cfg_value(config, "total_timesteps"),
            }
        )
    return runs["totalCount"], out


def survey():
    print(f"{ENTITY}/{PROJECT}  exp_name={EXP_NAME}  (unauthenticated)\n")
    found = {}
    for env_id in CLASSIC_CONTROL:
        try:
            total, runs = list_runs(env_id, first=1)
            seeds = sorted({r["seed"] for r in runs if r["seed"] is not None})
            flag = "" if total else "   <-- no reference available"
            print(f"  {env_id:<18} runs={total:<4}{flag}")
            if total:
                found[env_id] = total
        except Exception as exc:
            print(f"  {env_id:<18} ERROR {type(exc).__name__}: {exc}")
    return found


def fetch_history(run_id):
    spec = json.dumps({"keys": ["global_step", METRIC], "samples": SAMPLES})
    data = gql(
        HISTORY_QUERY,
        {
            "entity": ENTITY,
            "project": PROJECT,
            "run": run_id,
            "specs": [spec],
        },
    )
    sampled = data["project"]["run"]["sampledHistory"]
    rows = sampled[0] if sampled else []
    xs, ys = [], []
    for row in rows:
        if row.get(METRIC) is None or row.get("global_step") is None:
            continue
        xs.append(row["global_step"])
        ys.append(row[METRIC])
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.float32)


def fetch(env_id, max_seeds=3):
    total, runs = list_runs(env_id)
    if not total:
        print(f"{env_id}: no reference runs — nothing to overlay")
        return None

    # Prefer the most recent benchmark batch: run names end in a shared timestamp.
    def batch_of(r):
        parts = r["name"].rsplit("__", 1)
        return parts[1] if len(parts) == 2 and parts[1].isdigit() else ""

    batches = {}
    for r in runs:
        if r["state"] == "finished":
            batches.setdefault(batch_of(r), []).append(r)
    if not batches:
        print(f"{env_id}: found {total} runs but none finished")
        return None
    batch_key = max(batches)
    chosen = sorted(batches[batch_key], key=lambda r: (r["seed"] is None, r["seed"]))[:max_seeds]
    print(f"{env_id}: {total} runs total, using batch {batch_key!r} ({len(chosen)} seeds)")

    curves = {}
    for r in chosen:
        xs, ys = fetch_history(r["id"])
        if len(xs) == 0:
            print(f"  seed {r['seed']}: no {METRIC} points, skipping")
            continue
        curves[f"seed_{r['seed']}_x"] = xs
        curves[f"seed_{r['seed']}_y"] = ys
        print(
            f"  seed {r['seed']}: {len(xs):>5} points, "
            f"x up to {xs.max():,}, final≈{ys[-50:].mean():.1f}"
        )

    if not curves:
        return None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"cleanrl_ppo_{env_id}.npz"
    np.savez_compressed(out, **curves)
    print(f"  -> {out}")
    return out


def fetch_source(source, env_id, max_seeds=3):
    """Fetch a reference curve from any openrlbenchmark project in SOURCES."""
    src = SOURCES[source]
    filters = json.dumps(
        {f"config.{src['env_key']}": env_id, f"config.{src['algo_key']}": src["algo"]}
    )
    data = gql(
        RUNS_QUERY,
        {"entity": ENTITY, "project": src["project"], "filters": filters, "first": 200},
    )
    runs = data["project"]["runs"]
    if not runs["totalCount"]:
        print(f"{src['label']}/{env_id}: no runs")
        return None

    nodes = [e["node"] for e in runs["edges"]][:max_seeds]
    print(f"{src['label']}/{env_id}: {runs['totalCount']} runs, taking {len(nodes)}")

    spec = json.dumps({"keys": ["global_step", src["metric"]], "samples": SAMPLES})
    curves = {}
    for i, node in enumerate(nodes):
        d = gql(
            HISTORY_QUERY,
            {
                "entity": ENTITY,
                "project": src["project"],
                "run": node["name"],
                "specs": [spec],
            },
        )
        rows = (d["project"]["run"]["sampledHistory"] or [[]])[0]
        xs = [r["global_step"] for r in rows if r.get(src["metric"]) is not None]
        ys = [r[src["metric"]] for r in rows if r.get(src["metric"]) is not None]
        if not xs:
            continue
        curves[f"seed_{i}_x"] = np.asarray(xs, dtype=np.int64)
        curves[f"seed_{i}_y"] = np.asarray(ys, dtype=np.float32)
        print(f"   {node['displayName'][:44]:<46} {len(xs):>5} pts, final≈{np.mean(ys[-20:]):7.1f}")

    if not curves:
        return None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{src['project']}_{src['algo']}_{env_id}.npz"
    np.savez_compressed(out, **curves)
    print(f"   -> {out}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("env_ids", nargs="*", help="env_ids to fetch")
    p.add_argument("--survey", action="store_true", help="list which envs have references")
    p.add_argument("--source", default="cleanrl", choices=sorted(SOURCES),
                   help="which benchmark project to pull from")
    args = p.parse_args()

    if args.survey or not args.env_ids:
        survey()
        if not args.env_ids:
            print("\nPass env_ids to fetch, e.g.:")
            print("  python scripts/fetch_reference.py CartPole-v1")
            print("  python scripts/fetch_reference.py --source sb3 LunarLander-v2")
            return
    for env_id in args.env_ids:
        if args.source == "cleanrl":
            fetch(env_id)
        else:
            fetch_source(args.source, env_id)


if __name__ == "__main__":
    main()
