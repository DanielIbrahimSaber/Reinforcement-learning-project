"""Per-item regret of the 50-item agent against the classical baseline.

Answers: is the gap spread evenly, or concentrated in a few items whose economics
the agent cannot see in its observation?

    python scripts/diagnose_items.py --ckpt runs/dqn_v3_random50_seed0/dqn_best.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import ReorderPointPolicy
from rl import AgentPolicy
from scripts.compare import load_agent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def per_item_reward(env, policy, episodes, seed):
    e = env.unwrapped
    totals = np.zeros(e.n)
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        policy.reset()
        while True:
            obs, r, term, trunc, info = env.step(policy.act(obs, info))
            totals += (
                (e.price - e.unit_cost) * info["sales"]
                - e.holding_cost * info["stock"]
                - e.stockout_penalty * info["lost_sales"]
                - e.fixed_order_cost * (info["order_qty"] > 0)
            )
            if term or trunc:
                break
    return totals / episodes


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    env, agent, _ = load_agent(args.ckpt)
    e = env.unwrapped

    dqn = per_item_reward(env, AgentPolicy(env, agent), args.episodes, args.seed)
    base = per_item_reward(env, ReorderPointPolicy(env), args.episodes, args.seed)
    gap = dqn - base
    order = np.argsort(gap)

    print(f"{e.n} items, {args.episodes} episodes, seed {args.seed}")
    print(f"total DQN {dqn.sum():,.0f} | (s,Q) {base.sum():,.0f} | gap {gap.sum():+,.0f}\n")

    header = f"{'item':<10}{'mean':>6}{'lead':>6}{'margin':>8}{'hold%':>7}{'stockout%':>10}{'DQN':>10}{'(s,Q)':>10}{'gap':>9}"
    print("worst 8 items for the agent")
    print(header)
    for i in order[:8]:
        print(
            f"{e.names[i]:<10}{e.mean_demand[i]:>6.0f}{e.lead_time[i]:>6d}"
            f"{e.price[i] - e.unit_cost[i]:>8.2f}{e.holding_cost[i] / e.unit_cost[i]:>7.1%}"
            f"{e.stockout_penalty[i] / e.price[i]:>10.1%}"
            f"{dqn[i]:>10.1f}{base[i]:>10.1f}{gap[i]:>+9.1f}"
        )

    print("\nbest 3 items for the agent")
    print(header)
    for i in order[-3:]:
        print(
            f"{e.names[i]:<10}{e.mean_demand[i]:>6.0f}{e.lead_time[i]:>6d}"
            f"{e.price[i] - e.unit_cost[i]:>8.2f}{e.holding_cost[i] / e.unit_cost[i]:>7.1%}"
            f"{e.stockout_penalty[i] / e.price[i]:>10.1%}"
            f"{dqn[i]:>10.1f}{base[i]:>10.1f}{gap[i]:>+9.1f}"
        )

    behind = (gap < 0).sum()
    print(f"\nagent behind on {behind}/{e.n} items; median gap {np.median(gap):+.1f}; "
          f"worst quarter carries {gap[order[: e.n // 4]].sum():+,.0f} of {gap.sum():+,.0f}")


if __name__ == "__main__":
    main()
