"""Grid-search the two classical baselines so the comparison is honest.

The notebook's (s,Q)/(s,S) defaults (safety_days=2, order_days=5) were never
tuned. Reporting "RL loses to the baseline" only means something if the baseline
is the *best* baseline, not the hand-set one.

    python scripts/tune_baselines.py --episodes 60
"""

import argparse
import sys
from pathlib import Path

from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import OrderUpToPolicy, ReorderPointPolicy, ShopInventoryEnv, run_policy
from envs.extra_baselines import WeekdayOrderUpToPolicy, WeekdayReorderPointPolicy
from rl import DQNConfig, make_env


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--item", default="bread")
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--safety", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    p.add_argument("--order-days", type=float, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12])
    return p.parse_args()


def main():
    args = parse_args()
    env = make_env(DQNConfig(item=args.item))

    results = {}
    for cls in (ReorderPointPolicy, OrderUpToPolicy, WeekdayReorderPointPolicy, WeekdayOrderUpToPolicy):
        best = None
        for safety in args.safety:
            for order_days in args.order_days:
                pol = cls(env, safety_days=safety, order_days=order_days)
                m = run_policy(env, pol, args.episodes, seed=args.seed)
                ret = float(m["ret"].mean())
                key = (cls.__name__, safety, order_days)
                results[key] = (ret, float(m["fill"].mean()), float(m["orders"].mean()))
                if best is None or ret > best[0]:
                    best = (ret, safety, order_days, float(m["fill"].mean()))
        print(f"{cls.__name__:<22} best: safety_days={best[1]:<4} order_days={best[2]:<4} "
              f"return={best[0]:.1f} fill={best[3]:.1%}")

    print("\ntop 8 configurations")
    print(f"{'policy':<20}{'safety':>8}{'order_d':>9}{'return':>10}{'fill':>8}{'ord/ep':>9}")
    for (name, s, od), (ret, fill, orders) in sorted(results.items(), key=lambda kv: -kv[1][0])[:8]:
        print(f"{name:<20}{s:>8}{od:>9}{ret:>10.1f}{fill:>8.1%}{orders:>9.1f}")

    print("\ndefaults (safety=2, order_days=5) from the notebook:")
    for cls in (ReorderPointPolicy, OrderUpToPolicy):
        ret, fill, orders = results[(cls.__name__, 2.0, 5.0)]
        print(f"  {cls.__name__:<20}return={ret:.1f} fill={fill:.1%} orders/ep={orders:.1f}")

    print("\nweekday-aware policies, best per class:")
    for cls in (WeekdayReorderPointPolicy, WeekdayOrderUpToPolicy):
        best = max(((k, v) for k, v in results.items() if k[0] == cls.__name__), key=lambda kv: kv[1][0])
        _, s, od = best[0]
        ret, fill, orders = best[1]
        print(f"  {cls.__name__:<24}safety={s:<4} order_days={od:<4} "
              f"return={ret:.1f} fill={fill:.1%} orders/ep={orders:.1f}")


if __name__ == "__main__":
    main()
