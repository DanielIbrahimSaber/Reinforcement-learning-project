"""Product catalogue (saved to disk) and order recommendation. No Streamlit in here."""
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from envs import Item, ShopInventoryEnv
from envs.extra_baselines import WeekdayOrderUpToPolicy
from scripts.sensitivity import BREAD

DATA = Path(__file__).parent / "data" / "products.json"


@dataclass
class Product:
    name: str
    mean_demand: float          # average units sold per day
    capacity: int               # most units the shelf/storage can hold
    lead_time: int              # days from order to delivery
    price: float                # selling price
    unit_cost: float            # what the vendor pays
    holding_cost: float = 0.0   # per unit per day; 0 = 1% of unit cost
    stockout_penalty: float = 0.0  # per lost sale; 0 = 25% of price
    stock: int = 0              # last saved stock count
    on_order: int = 0           # last saved units on the way


def validate(p: Product, others) -> list:
    errs = []
    if not p.name.strip():
        errs.append("Name is required.")
    if p.name.strip().lower() in {o.name.strip().lower() for o in others}:
        errs.append("A product with this name already exists.")
    if p.mean_demand <= 0:
        errs.append("Average daily demand must be above 0.")
    if p.capacity < 1:
        errs.append("Capacity must be at least 1.")
    if p.lead_time < 1:
        errs.append("Lead time must be at least 1 day.")
    if p.price <= p.unit_cost:
        errs.append("Selling price must be higher than the unit cost.")
    if p.stock + p.on_order > p.capacity:
        errs.append("Stock plus units on order cannot exceed capacity.")
    return errs


def load() -> list:
    if not DATA.exists():
        return []
    try:
        raw = json.loads(DATA.read_text(encoding="utf-8"))
        names = {f.name for f in fields(Product)}
        return [Product(**{k: v for k, v in r.items() if k in names}) for r in raw]
    except Exception:
        DATA.replace(DATA.with_suffix(".bad.json"))  # keep the unreadable file, don't lose it
        return []


def save(products: list) -> None:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    tmp = DATA.with_suffix(".tmp")
    tmp.write_text(json.dumps([asdict(p) for p in products], indent=2), encoding="utf-8")
    os.replace(tmp, DATA)  # a crash mid-save never leaves a half-written file


def is_trained_item(p: Product) -> bool:
    """True only for the bread setup the DQN was trained on."""
    return all(getattr(p, k) == getattr(BREAD, k)
               for k in ("mean_demand", "capacity", "lead_time", "price", "unit_cost"))


def _rule(p: Product):
    item = Item(mean_demand=p.mean_demand, capacity=p.capacity, lead_time=p.lead_time,
                price=p.price, unit_cost=p.unit_cost, name=p.name,
                holding_cost=p.holding_cost or None, stockout_penalty=p.stockout_penalty or None)
    env = ShopInventoryEnv(items=[item])
    return env, WeekdayOrderUpToPolicy(env, safety_days=1.0, order_days=6.0)


def recommend(p: Product, weekday: int, stock: int, on_order: int, agent=None) -> int:
    """Units to order this morning. weekday: 0=Monday ... 6=Sunday."""
    env, rule = _rule(p)
    if agent is not None and is_trained_item(p):
        angle = 2 * np.pi * weekday / 7
        obs = np.array([stock / p.capacity, on_order / p.capacity, 0.0,
                        np.sin(angle), np.cos(angle)], dtype=np.float32)
        level = int(agent.greedy(obs)[0])
    else:
        info = {"weekday": weekday, "inventory_position": np.array([stock + on_order])}
        level = int(rule.act(None, info)[0])
    room = max(p.capacity - stock - on_order, 0)
    return int(min(level * env.order_step[0], room))


def outlook(p: Product, weekday: int, stock: int, on_order: int, seed: int, agent=None, days=14):
    """Simulate `days` days of following the advice (one random demand scenario)."""
    weekly = ShopInventoryEnv._weekly
    rng = np.random.default_rng(seed)
    pipe = [0] * p.lead_time
    pipe[0] = on_order
    rows = []
    for d in range(days):
        wd = (weekday + d) % 7
        order = recommend(p, wd, stock, sum(pipe), agent)
        pipe[p.lead_time - 1] += order
        demand = int(rng.poisson(p.mean_demand * weekly[wd]))
        sold = min(stock, demand)
        rows.append({"day": d + 1, "stock": stock, "order": order, "demand": demand, "lost": demand - sold})
        stock = stock - sold + pipe[0]
        pipe = pipe[1:] + [0]
    return rows
