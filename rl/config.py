"""Training configuration and environment factory."""

from dataclasses import dataclass
from typing import Optional

from envs import Item, ShopInventoryEnv

# ---------------------------------------------------------------------------
# Product presets.
#
# These are the hand-written items from the original notebook, used as a
# placeholder until the mentor provides the real sales ranges. To calibrate on
# real data, add an entry here (or pass `items=` directly to the factory).
# ---------------------------------------------------------------------------
PRODUCTS = {
    "bread": Item(mean_demand=20, capacity=250, lead_time=2, price=2.5, unit_cost=1.5, name="bread"),
    "milk": Item(mean_demand=6, capacity=80, lead_time=1, price=9.0, unit_cost=5.0, name="milk"),
    "coffee": Item(mean_demand=3, capacity=60, lead_time=4, price=30.0, unit_cost=18.0, name="coffee"),
    "rice": Item(mean_demand=10, capacity=140, lead_time=3, price=4.0, unit_cost=2.2, name="rice"),
}


@dataclass
class DQNConfig:
    # --- environment -------------------------------------------------------
    item: Optional[str] = "bread"  # key of PRODUCTS, or None to use `n_items` random items
    n_items: int = 50  # only used when `item` is None
    item_seed: int = 0
    horizon: int = 90
    n_levels: int = 15

    # --- optimisation ------------------------------------------------------
    total_episodes: int = 1500
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    hidden: int = 128
    target_sync: int = 500  # env steps between target-network copies
    warmup_steps: int = 1_000  # uniform-random steps before learning starts
    double: bool = True  # Double DQN target
    n_step: int = 3  # n-step returns (lead time is up to 4 days)
    item_features: bool = False  # pass static product metadata to the network

    # --- exploration -------------------------------------------------------
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.6  # fraction of total episodes spent decaying
    lr_final_frac: float = 0.1  # cosine decay floor, as a fraction of `lr`

    # --- bookkeeping -------------------------------------------------------
    eval_every: int = 50
    eval_episodes: int = 20
    seed: int = 0
    reward_scale: Optional[float] = None  # None -> estimated automatically


def make_env(cfg: DQNConfig, render_mode: Optional[str] = None) -> ShopInventoryEnv:
    if cfg.item is not None:
        items = [PRODUCTS[cfg.item]]
    else:
        items = None  # let the env build `n_items` random ones
    return ShopInventoryEnv(
        items=items,
        n_items=cfg.n_items,
        item_seed=cfg.item_seed,
        n_levels=cfg.n_levels,
        horizon=cfg.horizon,
        render_mode=render_mode,
    )
