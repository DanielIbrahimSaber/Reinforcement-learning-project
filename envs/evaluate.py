"""Baseline evaluation (extracted from `environment.ipynb`, cells 4 + 9)."""

import numpy as np


def run_policy(env, policy, episodes, seed=0):
    rets, fill, stock_avg, orders, units, stockout_days = [], [], [], [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        policy.reset()
        total, sold, dem, stocks, n_orders, n_units, so_days = 0.0, 0, 0, [], 0, 0, 0
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy.act(obs, info))
            done = term or trunc
            total += r
            sold += info["sales"].sum()
            dem += info["demand"].sum()
            stocks.append(info["stock"].sum())
            n_orders += int((info["order_qty"] > 0).sum())
            n_units += int(info["order_qty"].sum())
            so_days += int((info["lost_sales"] > 0).any())
        rets.append(total)
        fill.append(sold / max(dem, 1))
        stock_avg.append(np.mean(stocks))
        orders.append(n_orders)
        units.append(n_units)
        stockout_days.append(so_days / env.horizon)
    return {
        k: np.array(v)
        for k, v in dict(
            ret=rets, fill=fill, stock=stock_avg, orders=orders, units=units, so=stockout_days
        ).items()
    }


def evaluate(env, policies, episodes=200, seed=0, verbose=True):
    results = {}
    header = (
        f"{'Policy':<26}{'return (mean)':>16}{'fill rate':>11}"
        f"{'avg stock':>11}{'orders/ep':>11}{'stockout days':>15}"
    )
    if verbose:
        print(f"{episodes} episodes of {env.horizon} days, {env.n} items\n")
        print(header)
        print("-" * len(header))
    for pol in policies:
        m = run_policy(env, pol, episodes, seed=seed)
        results[pol.name] = m
        if verbose:
            print(
                f"{pol.name:<26}{m['ret'].mean():>14.1f}"
                f"{m['fill'].mean():>10.1%}{m['stock'].mean():>11.1f}"
                f"{m['orders'].mean():>11.1f}{m['so'].mean():>15.1%}"
            )
    return results
