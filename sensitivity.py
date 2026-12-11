"""Sensitivity analysis for the bread scenario (same 200 seeds as docs/comparison.md).

    python scripts/sensitivity.py
    python scripts/sensitivity.py --ckpt runs/dqn_v3_bread_seed0/dqn_best.pt
"""
import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import FixedOrderPolicy, Item, ReorderPointPolicy, ShopInventoryEnv, run_policy
from envs.extra_baselines import WeekdayOrderUpToPolicy

# same values as rl.config.PRODUCTS["bread"], copied so this runs without torch
BREAD = Item(mean_demand=20, capacity=250, lead_time=2, price=2.5, unit_cost=1.5, name="bread")


class ScenarioEnv(ShopInventoryEnv):
    """Shifts or adds noise to TRUE demand; policies still assume the original mean."""

    def __init__(self, lead=2, scale=1.0, k=None):
        super().__init__(items=[replace(BREAD, lead_time=lead)])
        self.scale, self.k = scale, k  # smaller k = higher demand variance

    def reset(self, *, seed=None, options=None):
        self._noise = np.random.default_rng((seed or 0) + 1_000_000)  # action-independent
        return super().reset(seed=seed)

    def step(self, action):
        base = self.mean_demand
        g = self._noise.gamma(self.k, 1 / self.k) if self.k else 1.0
        self.mean_demand = base * self.scale * g
        out = super().step(action)
        self.mean_demand = base
        return out


SCENARIOS = {
    "Base case": {},
    "Variance high (k=10)": dict(k=10),
    "Variance very high (k=4)": dict(k=4),
    "Demand -25%": dict(scale=0.75),
    "Demand +25%": dict(scale=1.25),
    "Lead time 1 day": dict(lead=1),
    "Lead time 3 days": dict(lead=3),
    "Lead time 4 days": dict(lead=4),
}


class DQNAdapter:
    """Feeds a lead-time-2 network under other lead times (later deliveries are merged)."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self):
        pass

    def act(self, obs, info):
        pipe = obs[1:-2]
        x = np.array([obs[0], pipe[0], pipe[1:].sum(), obs[-2], obs[-1]], dtype=np.float32)
        return self.agent.greedy(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="*", default=[], help="bread DQN checkpoints (one per seed)")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="docs/sensitivity.csv")
    args = p.parse_args()

    agents = []
    if args.ckpt:
        from scripts.compare import load_agent
        agents = [load_agent(c)[1] for c in args.ckpt]

    rows = []
    for scenario, kw in SCENARIOS.items():
        env = ScenarioEnv(**kw)
        policies = {
            "Fixed 7d": [FixedOrderPolicy(env, 7)],
            "(s,Q)": [ReorderPointPolicy(env)],
            "Weekday(s,S)": [WeekdayOrderUpToPolicy(env, safety_days=1.0, order_days=6.0)],
        }
        if agents:
            policies["DQN"] = [DQNAdapter(a) for a in agents]
        for name, group in policies.items():
            ms = [run_policy(env, pol, args.episodes, seed=args.seed) for pol in group]
            rows.append([scenario, name,
                         round(float(np.mean([m["ret"].mean() for m in ms])), 1),
                         round(float(np.mean([m["fill"].mean() for m in ms])) * 100, 1)])
            print(f"{scenario:<26}{name:<14}return {rows[-1][2]:>8}  fill {rows[-1][3]}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "policy", "return", "fill_pct"])
        w.writerows(rows)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
