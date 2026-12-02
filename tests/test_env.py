"""Environment invariants. Run with `python tests/test_env.py` (no pytest needed)."""

import sys
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import Item, ShopInventoryEnv, default_policies


def test_check_env():
    check_env(ShopInventoryEnv(), skip_render_check=True)


def test_seeding_is_reproducible():
    env = ShopInventoryEnv(n_items=5, item_seed=1)
    rng = np.random.default_rng(0)
    actions = [rng.integers(0, env.n_levels, size=env.n) for _ in range(30)]

    a = [env.reset(seed=7)[0].copy()]
    for act in actions:
        a.append(env.step(act)[0].copy())
    b = [env.reset(seed=7)[0].copy()]
    for act in actions:
        b.append(env.step(act)[0].copy())
    for x, y in zip(a, b):
        assert np.array_equal(x, y), "identical seeds must replay identically"


def test_same_seed_fair_across_policies():
    """Two different policies see the same demand stream for the same seed."""
    env = ShopInventoryEnv(n_items=3, item_seed=2)
    rp, _ = env.reset(seed=3)
    demand_rp = []
    for _ in range(20):
        _, _, _, _, info = env.step(np.array([0, 0, 0]))
        demand_rp.append(info["demand"].copy())

    env2 = ShopInventoryEnv(n_items=3, item_seed=2)
    env2.reset(seed=3)
    demand_rand = []
    for _ in range(20):
        _, _, _, _, info = env2.step(env2.action_space.sample())
        demand_rand.append(info["demand"].copy())

    for x, y in zip(demand_rp, demand_rand):
        assert np.array_equal(x, y), "demand must not depend on the action"


def test_observation_bounds():
    env = ShopInventoryEnv(n_items=4, item_seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    for _ in range(200):
        obs, _, term, trunc, _ = env.step(env.action_space.sample())
        assert obs.shape == env.observation_space.shape
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0), f"obs out of bounds: {obs.min()}..{obs.max()}"
        if term or trunc:
            obs, _ = env.reset()


def test_capacity_never_exceeded():
    env = ShopInventoryEnv(items=[Item(mean_demand=20, capacity=120, lead_time=3,
                                       price=2.5, unit_cost=1.5, name="bread")])
    env.reset(seed=0)
    max_action = np.full(env.n, env.n_levels - 1)
    for _ in range(env.horizon):
        _, _, term, trunc, info = env.step(max_action)
        on_order = info["on_order"]
        assert np.all(info["stock"] + on_order <= env.capacity), "stock + on-order exceeded capacity"
        if term or trunc:
            break


def test_episode_length():
    env = ShopInventoryEnv(horizon=40)
    env.reset(seed=0)
    steps = 0
    while True:
        _, _, term, trunc, _ = env.step(np.zeros(env.n, dtype=np.int64))
        steps += 1
        assert not term, "inventory env should never terminate"
        if trunc:
            break
    assert steps == 40, f"episode should last `horizon` steps, got {steps}"


def test_baselines_all_act_within_space():
    env = ShopInventoryEnv(n_items=6, item_seed=0)
    obs, info = env.reset(seed=0)
    for pol in default_policies(env):
        act = np.asarray(pol.act(obs, info))
        assert act.shape == (env.n,), f"{pol.name}: bad action shape {act.shape}"
        assert act.min() >= 0 and act.max() < env.n_levels, f"{pol.name}: action out of range"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
