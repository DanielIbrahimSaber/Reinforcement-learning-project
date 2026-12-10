"""Compare a trained agent (DQN or PPO) against the classical baselines.

Both are evaluated with the *same* episode seeds, so the comparison is fair.

    python scripts/compare.py --ckpt runs/dqn_bread_seed0/dqn.pt --episodes 200
    python scripts/compare.py --ckpt runs/ppo_bread_seed0/ppo.pt --episodes 200
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import ShopInventoryEnv, default_policies, evaluate
from envs.extra_baselines import WeekdayOrderUpToPolicy, WeekdayReorderPointPolicy
from rl import PRODUCTS, AgentPolicy, DQNAgent, DQNConfig, PPOAgent, PPOConfig

# tuned in scripts/tune_baselines.py (the notebook defaults already were the grid
# optimum for the plain policies; these are the weekday-aware strong references)
STRONG_BASELINES = [
    (WeekdayReorderPointPolicy, dict(safety_days=1.0, order_days=7.0)),
    (WeekdayOrderUpToPolicy, dict(safety_days=1.0, order_days=6.0)),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="path to dqn.pt / ppo.pt")
    p.add_argument("--algo", choices=["auto", "dqn", "ppo"], default="auto")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-baselines", action="store_true", help="only evaluate the agent")
    return p.parse_args()


def build_env(item, cfg) -> ShopInventoryEnv:
    return ShopInventoryEnv(
        items=None if item is None else [PRODUCTS[item]],
        n_items=cfg.n_items,
        item_seed=cfg.item_seed,
        n_levels=cfg.n_levels,
        horizon=cfg.horizon,
    )


def load_agent(ckpt_path: str, algo: str = "auto"):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if algo == "auto":
        algo = "ppo" if "total_steps" in blob["config"] else "dqn"

    if algo == "dqn":
        cfg = DQNConfig(**blob["config"])
        env = build_env(cfg.item, cfg)
        agent = DQNAgent(env, cfg)
        agent.q.load_state_dict(blob["model"])
        agent.q.eval()
        name = "DQN"
    else:
        cfg = PPOConfig(**blob["config"])
        env = build_env(cfg.item, cfg)
        agent = PPOAgent(env, cfg)
        agent.net.load_state_dict(blob["model"])
        agent.net.eval()
        name = "PPO"
    return env, agent, name


def main():
    args = parse_args()
    env, agent, agent_name = load_agent(args.ckpt, args.algo)
    print(f"loaded {args.ckpt} as {agent_name}: {env.n} item(s) {env.names}, horizon {env.horizon}\n")

    policies = [] if args.no_baselines else default_policies(env)
    if not args.no_baselines:
        policies += [cls(env, **kw) for cls, kw in STRONG_BASELINES]
    policies.append(AgentPolicy(env, agent, name=agent_name))
    results = evaluate(env, policies, episodes=args.episodes, seed=args.seed)

    print()
    print(f"{'policy':<26}{'return':>12}{'±std':>10}{'fill':>9}{'stock':>10}{'ord/ep':>9}{'SO days':>10}")
    print("-" * 86)
    for name in sorted(results, key=lambda k: -results[k]["ret"].mean()):
        m = results[name]
        print(
            f"{name:<26}{m['ret'].mean():>12.1f}{m['ret'].std():>10.1f}"
            f"{m['fill'].mean():>9.1%}{m['stock'].mean():>10.0f}{m['orders'].mean():>9.1f}{m['so'].mean():>10.1%}"
        )

    if args.no_baselines:
        return

    baseline_best = max((n for n in results if n != agent_name), key=lambda n: results[n]["ret"].mean())
    diff = results[agent_name]["ret"] - results[baseline_best]["ret"]
    ci = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))

    print(
        f"\n{agent_name} vs best baseline ({baseline_best}): "
        f"{diff.mean():+.1f} per episode (95% CI {diff.mean() - ci:+.1f} .. {diff.mean() + ci:+.1f})"
    )
    if diff.mean() - ci > 0:
        print(f"=> {agent_name} beats the baseline with statistical significance.")
    elif diff.mean() + ci < 0:
        print("=> baseline beats the agent with statistical significance.")
    else:
        print("=> difference is not significant at 95%.")


if __name__ == "__main__":
    main()
