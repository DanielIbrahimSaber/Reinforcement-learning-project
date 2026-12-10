"""Shop inventory replenishment environment.

Extracted from `environment.ipynb` (cell 2) without changes to the logic so it
can be imported by training / evaluation scripts.

Environment summary
-------------------
A shop sells `n` items. Each day the agent picks an order level per item
(`0..n_levels-1`, multiplied by `order_step`). Orders are capped so that
stock + on-order never exceeds capacity, and arrive after `lead_time` days.
Demand is Poisson with a weekday seasonality factor. Unmet demand is lost.

Reward per day = margin on sales
               - holding cost on leftover stock
               - stockout penalty on lost sales
               - fixed cost per item ordered
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class Item:
    mean_demand: float  # average units sold per day
    capacity: int  # max capacity including units on shelves and on order
    lead_time: int  # days from order to being in stock
    price: float  # price item is sold for
    unit_cost: float  # price paid for item
    holding_cost: Optional[float] = None  # per unit per day, default 1% of unit_cost
    stockout_penalty: Optional[float] = None  # per lost unit, default 25% of price
    name: Optional[str] = None


def random_items(n=50, seed=0):
    """Random catalogue of n items with different popularity, lead times and margins."""
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n):
        mean = float(np.clip(np.round(rng.lognormal(np.log(8), 0.6)), 2, 40))
        lead = int(rng.integers(1, 5))
        cost = round(float(rng.uniform(1, 12)), 2)
        price = round(cost * float(rng.uniform(1.3, 2.0)), 2)
        items.append(
            Item(
                mean_demand=mean,
                capacity=int(np.ceil(mean * (lead + rng.uniform(8, 14)))),
                lead_time=lead,
                price=price,
                unit_cost=cost,
                holding_cost=round(cost * float(rng.uniform(0.005, 0.02)), 3),
                stockout_penalty=round(price * float(rng.uniform(0.1, 0.4)), 2),
                name=f"item_{i:02d}",
            )
        )
    return items


class ShopInventoryEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    # relative demand by weekday
    _weekly = np.array([0.8, 0.8, 0.9, 1.0, 1.2, 1.5, 1.2])
    _weekly = _weekly / _weekly.mean()

    def __init__(
        self,
        items: Optional[Union[Sequence[Item], Sequence[dict]]] = None,
        n_items: int = 50,
        item_seed: int = 0,
        fixed_order_cost: float = 4.0,
        order_step: Union[str, int] = "auto",
        n_levels: int = 15,
        horizon: int = 90,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        if items is None:
            items = random_items(n_items, item_seed)
        items = [Item(**it) if isinstance(it, dict) else it for it in items]
        if len(items) < 1:
            raise ValueError("need at least one item")
        self.items = items
        self.n = len(items)
        self.names = [it.name or f"item_{i:02d}" for i, it in enumerate(items)]

        self.mean_demand = np.array([it.mean_demand for it in items], dtype=np.float64)
        self.capacity = np.array([it.capacity for it in items], dtype=np.int64)
        self.lead_time = np.array([it.lead_time for it in items], dtype=np.int64)
        self.price = np.array([it.price for it in items], dtype=np.float64)
        self.unit_cost = np.array([it.unit_cost for it in items], dtype=np.float64)
        self.holding_cost = np.array(
            [0.01 * it.unit_cost if it.holding_cost is None else it.holding_cost for it in items]
        )
        self.stockout_penalty = np.array(
            [0.25 * it.price if it.stockout_penalty is None else it.stockout_penalty for it in items]
        )
        if (self.lead_time < 1).any():
            raise ValueError("lead_time must be >= 1 day")
        if (self.capacity < 1).any() or (self.mean_demand <= 0).any():
            raise ValueError("capacity and mean_demand must be positive")

        self.fixed_order_cost = float(fixed_order_cost)
        if order_step == "auto":
            self.order_step = np.maximum(1, np.round(self.mean_demand / 2)).astype(np.int64)
        else:
            self.order_step = np.full(self.n, int(order_step), dtype=np.int64)
        self.n_levels, self.horizon = int(n_levels), int(horizon)
        self.max_lead = int(self.lead_time.max())

        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        self.render_mode = render_mode

        self.action_space = spaces.MultiDiscrete([self.n_levels] * self.n)
        obs_dim = self.n + self.n * self.max_lead + 2
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32)

    @property
    def weekday(self) -> int:
        return int((self._dow0 + self.day) % 7)

    def _obs(self) -> np.ndarray:
        angle = 2 * np.pi * self.weekday / 7
        obs = np.concatenate(
            [
                self.stock / self.capacity,
                (self.pipeline / self.capacity[:, None]).ravel(),
                [np.sin(angle), np.cos(angle)],
            ]
        )
        return obs.astype(np.float32)

    def _info(self, **extra) -> dict:
        on_order = self.pipeline.sum(axis=1)
        return {
            "day": self.day,
            "weekday": self.weekday,
            "stock": self.stock.copy(),
            "on_order": on_order,
            "inventory_position": self.stock + on_order,
            **extra,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.day = 0
        self._dow0 = int(self.np_random.integers(7))
        self.pipeline = np.zeros((self.n, self.max_lead), dtype=np.int64)
        low, high = np.ceil(2 * self.mean_demand).astype(np.int64), np.ceil(4 * self.mean_demand).astype(np.int64)
        self.stock = np.minimum(self.np_random.integers(low, high + 1), self.capacity).astype(np.int64)
        return self._obs(), self._info()

    def step(self, action):
        levels = np.clip(np.asarray(action, dtype=np.int64), 0, self.n_levels - 1)

        # orders, makes sure that stock + on-order never exceeds capacity
        on_order = self.pipeline.sum(axis=1)
        room = np.maximum(self.capacity - self.stock - on_order, 0)
        order_qty = np.minimum(levels * self.order_step, room)
        for i in np.flatnonzero(order_qty > 0):
            self.pipeline[i, self.lead_time[i] - 1] += order_qty[i]

        # demand and sales
        demand = self.np_random.poisson(self.mean_demand * self._weekly[self.weekday])
        sales = np.minimum(self.stock, demand)
        lost = demand - sales
        self.stock = self.stock - sales

        # reward
        reward = float(
            ((self.price - self.unit_cost) * sales).sum()
            - (self.holding_cost * self.stock).sum()
            - (self.stockout_penalty * lost).sum()
            - self.fixed_order_cost * (order_qty > 0).sum()
        )

        # deliveries arrive, pipeline advances one day
        self.stock = self.stock + self.pipeline[:, 0]
        self.pipeline = np.roll(self.pipeline, -1, axis=1)
        self.pipeline[:, -1] = 0
        self.day += 1

        truncated = self.day >= self.horizon
        info = self._info(demand=demand, sales=sales, lost_sales=lost, order_qty=order_qty)
        return self._obs(), reward, False, truncated, info

    # -- rendering -------------------------------------------------------
    def _render_image(self) -> np.ndarray:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        on_order = self.pipeline.sum(axis=1)
        fig = Figure(figsize=(max(8, 0.28 * self.n + 2), 4), dpi=90)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        x = np.arange(self.n)
        ax.bar(x, self.stock / self.capacity, color="tab:blue", label="stock on hand")
        ax.bar(
            x,
            on_order / self.capacity,
            bottom=self.stock / self.capacity,
            color="tab:orange",
            alpha=0.7,
            label="on order",
        )
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_ylim(0, 1.1)
        ax.set_xlim(-0.7, self.n - 0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(self.names, rotation=90, fontsize=6)
        ax.set_ylabel("fraction of shelf capacity")
        ax.set_title(f"Day {self.day} | {self.n} items | total stock {int(self.stock.sum())}")
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        fig.tight_layout()
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_image()
        return None


try:
    gym.register(id="ShopInventory-v0", entry_point=ShopInventoryEnv)
except gym.error.Error:
    pass
