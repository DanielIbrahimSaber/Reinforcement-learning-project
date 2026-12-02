"""Baseline policies for `ShopInventoryEnv` (extracted from `environment.ipynb`, cell 3)."""

import numpy as np


class Policy:
    name = "policy"

    def __init__(self, env):
        e = env.unwrapped
        self.mean, self.lead = e.mean_demand, e.lead_time
        self.step_size, self.n_levels, self.n = e.order_step, e.n_levels, e.n

    def reset(self):
        pass

    def _to_levels(self, qty):
        return np.clip(np.rint(np.asarray(qty) / self.step_size), 0, self.n_levels - 1).astype(np.int64)

    def act(self, obs, info):
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "Random"

    def __init__(self, env, seed=0):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)

    def act(self, obs, info):
        return self.rng.integers(0, self.n_levels, size=self.n)


class NoOrderPolicy(Policy):
    name = "NoOrder"

    def act(self, obs, info):
        return np.zeros(self.n, dtype=np.int64)


class FixedOrderPolicy(Policy):
    def __init__(self, env, period_days=7, quantity=None):
        super().__init__(env)
        self.period = period_days
        qty = self.mean * period_days if quantity is None else np.asarray(quantity, dtype=float)
        self.levels = self._to_levels(qty)
        self.name = f"FixedOrder(every {period_days}d)"

    def act(self, obs, info):
        if info["day"] % self.period == 0:
            return self.levels.copy()
        return np.zeros(self.n, dtype=np.int64)


class ReorderPointPolicy(Policy):
    name = "ReorderPoint(s,Q)"

    def __init__(self, env, safety_days=2.0, order_days=5.0):
        super().__init__(env)
        self.s = self.mean * (self.lead + safety_days)
        self.levels = self._to_levels(self.mean * order_days)

    def act(self, obs, info):
        need = info["inventory_position"] <= self.s
        return np.where(need, self.levels, 0)


class OrderUpToPolicy(Policy):
    name = "OrderUpTo(s,S)"

    def __init__(self, env, safety_days=2.0, order_days=5.0):
        super().__init__(env)
        self.s = self.mean * (self.lead + safety_days)
        self.S = self.s + self.mean * order_days

    def act(self, obs, info):
        need = info["inventory_position"] <= self.s
        return self._to_levels(np.where(need, self.S - info["inventory_position"], 0))


def default_policies(env):
    return [
        RandomPolicy(env),
        NoOrderPolicy(env),
        FixedOrderPolicy(env, period_days=3),
        FixedOrderPolicy(env, period_days=7),
        ReorderPointPolicy(env),
        OrderUpToPolicy(env),
    ]
