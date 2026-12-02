# Results so far

Environment: `ShopInventoryEnv`, single product `bread`
(`mean_demand=20`, `capacity=250`, `lead_time=2`, `price=2.5`, `unit_cost=1.5`),
90-day episodes, 15 order levels (step 10 units).

## Baseline leaderboard

200 episodes, identical seeds for every policy:

| Policy | Return | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|
| ReorderPoint (s,Q) | **1624.3** | 99.9% | 90 | 18.4 | 0.3% |
| OrderUpTo (s,S) | 1624.1 | 99.9% | 96 | 16.7 | 0.3% |
| FixedOrder (7d) | 1604.4 | 99.4% | 109 | 13.0 | 1.5% |
| FixedOrder (3d) | 1581.3 | 99.2% | 72 | 30.0 | 2.2% |
| Random | 1212.6 | 99.9% | 203 | 83.8 | 0.2% |
| NoOrder | −1021.4 | 3.5% | 1 | 0.0 | 97.1% |

## DQN

| Run | Config | Return | Gap vs (s,Q) |
|---|---|---:|---:|
| v1 (`runs/dqn_bread_seed0`) | 1500 ep, lr 1e-3, 1-step, vanilla TD | **1606.9** | −17.4 (−1.1%) |
| v2 (`runs/dqn_v2_bread_seed0`) | 2500 ep, lr 5e-4, n-step 3, Double DQN | 1465.3 | −159.0 (−9.8%) |

v2 regressed because it learned to place **60 small orders/episode** instead of
~18 larger ones; at $4 fixed cost per order that alone costs ~$240 per episode.
This is the next thing to fix (see below).

## What is implemented

- Factored Q-network: `Q(s,a) = Σ_i Q_i(s_i,a_i)`, exact for the greedy action,
  output `n × 15` instead of `15^n` — verified by brute force over 15³ actions.
- Double DQN, n-step returns, reward scaling, target network.
- Truncation bootstrapping (the time limit is not a terminal state).
- PPO with per-item categorical heads, GAE, clipping, entropy bonus.
- Full test suite: `tests/test_env.py` (7) and `tests/test_learning.py` (6).

## Known issues / TODO

1. **Order frequency.** The agent over-orders in small quantities. Options:
   coarser `order_step`, larger `fixed_order_cost`, or penalise ordering in the
   observation; easiest is to reduce `n_levels` to ~8 so the smallest order is
   bigger.
2. **PPO** did not finish. The first attempt collapsed to "never order"
   (greedy return −1016) because of a GAE episode-boundary bug, now fixed but
   unverified. Needs a full 300k-step run.
3. **Multi-seed** error bars are not done yet
   (`scripts/multiseed.py` is ready, needs a long run).
4. **Weekday seasonality** is the theoretical edge over (s,Q) — the baseline
   ignores day-of-week while the state includes it. Not exploited yet.
5. The 50-item catalogue is untested (only the single product).

## Reproduce

```powershell
python scripts/smoke_test.py
python scripts/train_dqn.py --item bread --episodes 1500 --lr 1e-3 --n-step 1
python scripts/compare.py --ckpt runs/dqn_bread_seed0/dqn.pt --episodes 200
```
