"""Extra baselines that use information the notebook's policies ignore.

`ReorderPointPolicy` and `OrderUpToPolicy` use a constant reorder point, which
implicitly assumes flat demand. Demand here has a strong weekday pattern
(0.8x .. 1.5x, mean 1.0), and the state exposes the weekday. A weekday-aware
(s,Q) is therefore the fair "strong classical" reference: it isolates how much
of the remaining headroom is actually due to seasonality.
"""

import numpy as np

from .baselines import Policy


class WeekdayReorderPointPolicy(Policy):
    """(s,Q) whose reorder point covers the expected demand of the coming lead time."""

    name = "Weekday(s,Q)"

    def __init__(self, env, safety_days=2.0, order_days=5.0):
        super().__init__(env)
        e = env.unwrapped
        self.weekly = np.asarray(e._weekly, dtype=float)
        self.safety_days = float(safety_days)
        self.order_days = float(order_days)

    def _expected_lead_demand(self, weekday: int) -> np.ndarray:
        out = np.zeros(self.n, dtype=float)
        for i, L in enumerate(self.lead):
            out[i] = sum(self.weekly[(weekday + k + 1) % 7] for k in range(int(L)))
        return out

    def act(self, obs, info):
        weekday = int(info["weekday"])
        lead_demand = self._expected_lead_demand(weekday)  # in units of mean demand
        s = self.mean * (lead_demand + self.safety_days)

        # order size scales with the demand expected when the order lands
        horizon = self.lead.astype(int) + 1
        landing = np.array([self.weekly[(weekday + h) % 7] for h in horizon])
        qty = self.mean * self.order_days * landing

        need = info["inventory_position"] <= s
        levels = self._to_levels(np.where(need, qty, 0.0))
        return levels


class WeekdayOrderUpToPolicy(WeekdayReorderPointPolicy):
    """Weekday-aware order-up-to level."""

    name = "Weekday(s,S)"

    def act(self, obs, info):
        weekday = int(info["weekday"])
        lead_demand = self._expected_lead_demand(weekday)
        s = self.mean * (lead_demand + self.safety_days)
        horizon = self.lead.astype(int) + 1
        landing = np.array([self.weekly[(weekday + h) % 7] for h in horizon])
        target = s + self.mean * self.order_days * landing

        need = info["inventory_position"] <= s
        return self._to_levels(np.where(need, target - info["inventory_position"], 0.0))
