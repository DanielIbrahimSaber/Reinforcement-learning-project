# Policy comparison

200 episodes of 90 days, 1 item(s), seed 42.

| Policy | Return | ±std | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|---:|
| Weekday(s,S) | 1636.4 | 43.0 | 99.6% | 88 | 13.7 | 1.4% |
| DQN | 1636.2 | 42.2 | 99.8% | 86 | 16.3 | 0.6% |
| Weekday(s,Q) | 1634.5 | 44.0 | 99.5% | 89 | 13.6 | 1.6% |
| ReorderPoint(s,Q) | 1624.3 | 42.3 | 99.9% | 90 | 18.4 | 0.3% |
| OrderUpTo(s,S) | 1624.1 | 42.0 | 99.9% | 96 | 16.7 | 0.3% |
| FixedOrder(every 7d) | 1604.4 | 48.1 | 99.4% | 109 | 13.0 | 1.5% |
| FixedOrder(every 3d) | 1581.3 | 49.7 | 99.2% | 72 | 30.0 | 2.2% |
| Random | 1212.6 | 45.0 | 99.9% | 203 | 83.8 | 0.2% |
| NoOrder | -1021.4 | 33.1 | 3.5% | 1 | 0.0 | 97.1% |

## Paired differences

Mean per-episode difference against each baseline, with a 95% CI.

| Agent | vs | diff | 95% CI | verdict |
|---|---|---:|---|---|
| DQN | Random | +423.6 | [+421.8, +425.4] | agent better |
| DQN | NoOrder | +2657.6 | [+2647.7, +2667.5] | agent better |
| DQN | FixedOrder(every 3d) | +54.9 | [+51.2, +58.7] | agent better |
| DQN | FixedOrder(every 7d) | +31.8 | [+28.7, +34.9] | agent better |
| DQN | ReorderPoint(s,Q) | +11.9 | [+10.8, +13.0] | agent better |
| DQN | OrderUpTo(s,S) | +12.1 | [+10.9, +13.2] | agent better |
| DQN | Weekday(s,Q) | +1.7 | [-0.1, +3.6] | no difference |
| DQN | Weekday(s,S) | -0.2 | [-1.8, +1.4] | no difference |