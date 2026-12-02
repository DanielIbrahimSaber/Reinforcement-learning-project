"""Multi-seed training + evaluation, for error bars in the report.

    python scripts/multiseed.py --seeds 0 1 2 --episodes 1000
    python scripts/multiseed.py --algo ppo --seeds 0 1 2 --steps 70000

Each seed trains its own agent, then all agents (and the baselines) are scored on
the same held-out episode seeds.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import default_policies, evaluate, run_policy
from rl import AgentPolicy, DQNConfig, PPOConfig, train, train_ppo


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    p.add_argument("--item", default="bread")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=1000, help="used by dqn")
    p.add_argument("--steps", type=int, default=90_000, help="used by ppo")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--eval-seed", type=int, default=9_999)
    p.add_argument("--out", default="runs/multiseed")
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    agent_returns = []
    for seed in args.seeds:
        print(f"\n===== {args.algo} seed {seed} =====")
        if args.algo == "dqn":
            cfg = replace(DQNConfig(), item=args.item, seed=seed, total_episodes=args.episodes)
            res = train(cfg, out_dir=out_root / f"{args.algo}_seed{seed}", log=lambda s: print(s, flush=True))
        else:
            cfg = replace(PPOConfig(), item=args.item, seed=seed, total_steps=args.steps)
            res = train_ppo(cfg, out_dir=out_root / f"{args.algo}_seed{seed}", log=lambda s: print(s, flush=True))

        env = res["env"]
        metrics = run_policy(env, AgentPolicy(env, res["agent"], name=args.algo.upper()),
                             args.eval_episodes, seed=args.eval_seed)
        agent_returns.append(metrics["ret"])
        print(f"seed {seed}: eval return {metrics['ret'].mean():.1f} ± {metrics['ret'].std():.1f}")

    # baselines once, on the same evaluation seeds
    env = res["env"]
    baseline = evaluate(env, default_policies(env), episodes=args.eval_episodes,
                        seed=args.eval_seed, verbose=False)

    stacked = np.stack(agent_returns)  # (n_seeds, n_episodes)
    summary = {
        "algo": args.algo,
        "item": args.item,
        "seeds": args.seeds,
        "agent_mean": float(stacked.mean()),
        "agent_std_across_seeds": float(stacked.mean(axis=1).std(ddof=1)) if len(args.seeds) > 1 else 0.0,
        "baselines": {k: {"mean": float(v["ret"].mean()), "std": float(v["ret"].std())}
                      for k, v in baseline.items()},
    }

    print("\n===== summary =====")
    print(f"{args.algo.upper():<26}{summary['agent_mean']:>12.1f}{summary['agent_std_across_seeds']:>10.1f}")
    for name, m in sorted(summary["baselines"].items(), key=lambda kv: -kv[1]["mean"]):
        print(f"{name:<26}{m['mean']:>12.1f}{m['std']:>10.1f}")
    print("(columns: return mean, std across seeds / across episodes)")

    with open(out_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsaved -> {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
