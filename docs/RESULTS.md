# Results so far

Environment: `ShopInventoryEnv`, single product `bread`
(`mean_demand=20`, `capacity=250`, `lead_time=2`, `price=2.5`, `unit_cost=1.5`),
90-day episodes, 15 order levels (step = 10 units).
All numbers below are 200 episodes with identical seeds for every policy, so the
per-episode differences are paired.

## Headline

| | Return (200 eps) | Fill rate | Stockout days |
|---|---:|---:|---:|
| **DQN (v3, 3 seeds)** | **1639.0 ± 2.4** | 99.8% | ~0.9% |
| ReorderPoint (s,Q) — the notebook baseline | 1624.3 | 99.9% | 0.3% |
| Weekday-aware (s,S) — strongest hand-built policy | 1636.4 | 99.6% | 1.4% |
| Random | 1212.6 | 99.9% | 0.2% |
| NoOrder | −1021.4 | 3.5% | 97.1% |

Three seeds, same 200 evaluation seeds:

| Seed | Return | vs (s,Q) | vs Weekday(s,S) |
|---|---:|---|---|
| 0 | 1636.2 | +11.9 [+10.8, +13.0] | −0.2 [−1.8, +1.4] |
| 1 | 1640.3 | +16.0 [+14.7, +17.3] | +3.8 [+2.1, +5.5] |
| 2 | 1640.4 | +16.1 [+14.9, +17.2] | +3.9 [+2.2, +5.7] |
| **mean** | **1639.0 ± 2.4** | | |

- Every seed beats `(s,Q)` significantly (+1.0% on average).
- 2 of 3 seeds also beat the weekday-aware `(s,S)`, the third ties.
- The agent reaches this while using only the raw state, whereas the baselines
  were tuned on a 70-point grid with knowledge of the demand pattern.

Full table and every pairwise CI: [`docs/comparison.md`](comparison.md).

## Baselines

| Policy | Return | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|
| Weekday(s,S) | 1636.4 | 99.6% | 88 | 13.7 | 1.4% |
| Weekday(s,Q) | 1634.5 | 99.5% | 89 | 13.6 | 1.6% |
| ReorderPoint (s,Q) | 1624.3 | 99.9% | 90 | 18.4 | 0.3% |
| OrderUpTo (s,S) | 1624.1 | 99.9% | 96 | 16.7 | 0.3% |
| FixedOrder (7d) | 1604.4 | 99.4% | 109 | 13.0 | 1.5% |
| FixedOrder (3d) | 1581.3 | 99.2% | 72 | 30.0 | 2.2% |
| Random | 1212.6 | 99.9% | 203 | 83.8 | 0.2% |
| NoOrder | −1021.4 | 3.5% | 1 | 0.0 | 97.1% |

### Are the baselines tuned?

`scripts/tune_baselines.py` grid-searches `safety_days ∈ {0..6}` ×
`order_days ∈ {1..12}` (70 configurations, 60 episodes each, seed 777):

```
ReorderPointPolicy  best: safety_days=2 order_days=5  return=1620.2
OrderUpToPolicy     best: safety_days=2 order_days=5  return=1621.6
```

**The notebook defaults are already the grid optimum**, so the baseline is not a
straw man.

### How much is seasonality worth?

The weekday-aware policies (`envs/extra_baselines.py`) use the same `(s,Q)` /
`(s,S)` rule but scale the reorder point by the demand expected over the lead
time. Tuned, they reach 1634–1636, i.e. **+0.75% over the flat-demand policy**.
That is the whole size of the seasonality prize, and it is what the DQN ends up
capturing on its own.

## DQN runs

| Run | Config | Return | Note |
|---|---|---:|---|
| v1 | 1500 ep, lr 1e-3, 1-step | 1606.9 | under-stocked; truncation treated as terminal |
| v2 | 2500 ep, lr 5e-4, n-step 3, Double | 1465.3 | n-step made small frequent orders attractive (60 orders/ep) |
| **v3** | 4000 ep, lr 1e-3 → 1e-4 cosine, 1-step, Double, best-checkpoint | **1636.2** | 16.3 orders/ep, 0.6% stockout days |

Three fixes moved v1 → v3:

1. **Truncation bootstrapping** — the 90-day cut-off was treated as a terminal
   state, so the agent stopped restocking near the end of every episode.
2. **Best-checkpoint selection** — the final weights were not the best ones
   (v2's last checkpoint scored 1465 while its best scored 1615).
3. **LR decay + lower ε floor** — action-value gaps are tiny here (Q ≈ 274 for
   both "order" and "don't order" at mid stock), so a constant 1e-3 lr never
   settled.

Learning curve: [`figures/learning_curve.png`](../figures/learning_curve.png).

## PPO (the comparison arm)

Same environment, same 200 evaluation seeds:

| Agent | Return | Fill rate | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|
| DQN (seed 0) | 1636.2 | 99.8% | 16.3 | 0.6% |
| ReorderPoint (s,Q) | 1624.3 | 99.9% | 18.4 | 0.3% |
| **PPO (greedy)** | **1496.6** | 95.8% | 17.8 | 7.0% |
| Random | 1212.6 | 99.9% | 83.8 | 0.2% |

PPO is 8.5% behind DQN and behind every deterministic baseline, with a
statistically significant gap (−139.9 [−146.3, −133.4] vs the best baseline).

### Why PPO loses here

Two things, both worth reporting rather than hiding:

1. **Sample efficiency.** DQN draws 4000 × 90 = 360k transitions but replays each
   one many times through the buffer. PPO used 300k fresh transitions and threw
   them away after one pass. With action-value gaps of ~1 unit against
   episode-level noise of ~40, that reuse is exactly what makes DQN work here.
2. **A degenerate mode for most of training.** PPO's greedy action was "never
   order" (−1028) from step 50k to 250k, while its *sampled* policy scored
   1232 → 1467 — i.e. it had learned a state-independent mixture rather than a
   policy. It only escaped at ~step 275k, when greedy jumped to 1485.

Two entropy settings were tried: `ent_coef=0.003` collapsed the entropy from 2.70
to 0.06 within 45k steps and froze at 1201; `ent_coef=0.05` kept it exploring but
the mode stayed degenerate for 250k steps. The reported run uses 0.05.

This is a result about the method on this problem, not a bug: the tests that would
catch a broken GAE (KL at update 1, advantage sign, truncation bootstrap) all pass.

## What is implemented

- Factored Q-network `Q(s,a) = Σ_i Q_i(s_i,a_i)`, exact for the greedy action,
  output `n × 15` instead of `15^n` — verified by brute force over 15³ actions.
- Double DQN, n-step returns, reward scaling, target network, cosine lr decay,
  best-checkpoint selection.
- PPO with per-item categorical heads, GAE (with time-limit bootstrap), clipping.
- Tests: `tests/test_env.py` (7) and `tests/test_learning.py` (6).

## Open

1. **Order frequency** — on 50 items the agent places 1562 small orders per
   episode against the baseline's 927. Coarser `order_step` or a stronger fixed
   order cost in the reward would target this directly.
2. **PPO sample budget** — 1.5M+ steps instead of 300k would be the fair test of
   whether PPO can close the gap; the 1-item run suggests it needs roughly 5x
   more data than DQN.
3. **Real demand data** — `PRODUCTS` are placeholders from the notebook; they
   still need the mentor's sales ranges.

## Why the 50-item case matters

The 50 items are fully independent: each has its own capacity, lead time and
demand, and the reward is a sum over items. So `Q(s,a) = Σ_i Q_i(s_i,a_i)` is
**exact** here, and one shared trunk learns 50 policies at once.

For the classical side, `(s,Q)` has to be tuned per item — with 50 items that is
50 grid searches, and the notebook's heuristic just applies the same rule to
every item. That is the regime where RL should actually pay off, rather than the
1-item case where a hand-tuned rule already sits near the optimum.

50 random items (`item_seed=0`), 100 episodes, seed 42:

| Policy | Return (100 eps, seed 42) | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|
| ReorderPoint (s,Q) | **189,109** | 99.3% | 2134 | 927 | 29.6% |
| OrderUpTo (s,S) | 188,621 | 99.4% | 2247 | 835 | 28.4% |
| Weekday(s,S) | 187,386 | 98.4% | 2049 | 708 | 77.5% |
| Weekday(s,Q) | 187,164 | 98.4% | 2065 | 701 | 77.4% |
| DQN (no item features) | 186,326 | 99.1% | 2066 | 1562 | 48.2% |
| DQN (+ item features) | 185,549 | 98.9% | 2424 | 1129 | 55.7% |
| FixedOrder (3d) | 181,958 | 98.0% | 2089 | 1500 | 74.4% |
| FixedOrder (7d) | 176,969 | 95.9% | 2345 | 650 | 78.7% |
| Random | 152,822 | 99.5% | 5216 | 4161 | 5.2% |
| NoOrder | −138,245 | 3.3% | 18 | 0 | 98.9% |

The agent lands at **98.5% of `(s,Q)`** — close, but it does not beat a heuristic
that gets a hand-tuned rule for free on every item. Its behaviour differs in a
telling way: it places 1562 orders per episode against 927, and is out of stock
on 48% of days against 30%, while matching the fill rate.

### Where the remaining gap comes from

`scripts/diagnose_items.py` decomposes the per-item reward for both policies. The
gap is **not** a few broken items — the agent is behind on 43 of 50 items, with a
median of −47.7 per item per 60 episodes, and the worst quarter carries only 57%
of the total.

The first hypothesis was that the observation carries no economics, so two items
with the same normalised state but different margins are indistinguishable while
`(s,Q)` is built from `mean_demand` and `lead_time` directly. **That hypothesis
was tested and rejected**: `DQNConfig.item_features` feeds static product
metadata (margin, shelf cost, stockout cost, storage) and the result got slightly
*worse* (185,549 vs 186,326).

So the gap is estimation precision plus the order-frequency habit, not missing
item identity. Making the agent order in larger, less frequent batches is the
concrete next step.

## Reproduce

```powershell
python scripts/smoke_test.py
python scripts/tune_baselines.py --episodes 60
python scripts/train_dqn.py --item bread --episodes 4000 --lr 1e-3 --n-step 1 `
    --batch-size 128 --eps-end 0.02 --eps-decay-frac 0.4 `
    --eval-every 250 --eval-episodes 50 --out runs/dqn_v3_bread_seed0
python scripts/report_table.py --ckpt runs/dqn_v3_bread_seed0/dqn_best.pt --episodes 200
python scripts/plot.py --run runs/dqn_v3_bread_seed0 --out figures

# comparison arm
python scripts/train_ppo.py --item bread --steps 300000 --lr 3e-4 --ent-coef 0.05 `
    --eval-every 25000 --eval-episodes 30 --out runs/ppo_v4_bread_seed0
```
