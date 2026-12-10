# Policy comparison

200 episodes of 90 days, 1 item(s), seed 42.

| Policy | Return | ±std | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|---:|
| DQN[dqn_v3_bread_seed2] | 1640.4 | 40.6 | 99.8% | 82 | 16.1 | 0.9% |
| DQN[dqn_v3_bread_seed1] | 1640.3 | 40.8 | 99.7% | 81 | 16.1 | 1.1% |
| Weekday(s,S) | 1636.4 | 43.0 | 99.6% | 88 | 13.7 | 1.4% |
| DQN[dqn_v3_bread_seed0] | 1636.2 | 42.2 | 99.8% | 86 | 16.3 | 0.6% |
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
| DQN[dqn_v3_bread_seed0] | Random | +423.6 | [+421.8, +425.4] | agent better |
| DQN[dqn_v3_bread_seed0] | NoOrder | +2657.6 | [+2647.7, +2667.5] | agent better |
| DQN[dqn_v3_bread_seed0] | FixedOrder(every 3d) | +54.9 | [+51.2, +58.7] | agent better |
| DQN[dqn_v3_bread_seed0] | FixedOrder(every 7d) | +31.8 | [+28.7, +34.9] | agent better |
| DQN[dqn_v3_bread_seed0] | ReorderPoint(s,Q) | +11.9 | [+10.8, +13.0] | agent better |
| DQN[dqn_v3_bread_seed0] | OrderUpTo(s,S) | +12.1 | [+10.9, +13.2] | agent better |
| DQN[dqn_v3_bread_seed0] | Weekday(s,Q) | +1.7 | [-0.1, +3.6] | no difference |
| DQN[dqn_v3_bread_seed0] | Weekday(s,S) | -0.2 | [-1.8, +1.4] | no difference |
| DQN[dqn_v3_bread_seed1] | Random | +427.7 | [+425.8, +429.6] | agent better |
| DQN[dqn_v3_bread_seed1] | NoOrder | +2661.7 | [+2652.0, +2671.3] | agent better |
| DQN[dqn_v3_bread_seed1] | FixedOrder(every 3d) | +59.0 | [+55.2, +62.8] | agent better |
| DQN[dqn_v3_bread_seed1] | FixedOrder(every 7d) | +35.9 | [+32.7, +39.0] | agent better |
| DQN[dqn_v3_bread_seed1] | ReorderPoint(s,Q) | +16.0 | [+14.7, +17.3] | agent better |
| DQN[dqn_v3_bread_seed1] | OrderUpTo(s,S) | +16.1 | [+14.8, +17.4] | agent better |
| DQN[dqn_v3_bread_seed1] | Weekday(s,Q) | +5.8 | [+3.9, +7.7] | agent better |
| DQN[dqn_v3_bread_seed1] | Weekday(s,S) | +3.8 | [+2.1, +5.5] | agent better |
| DQN[dqn_v3_bread_seed2] | Random | +427.8 | [+425.9, +429.7] | agent better |
| DQN[dqn_v3_bread_seed2] | NoOrder | +2661.8 | [+2652.1, +2671.4] | agent better |
| DQN[dqn_v3_bread_seed2] | FixedOrder(every 3d) | +59.1 | [+55.4, +62.9] | agent better |
| DQN[dqn_v3_bread_seed2] | FixedOrder(every 7d) | +36.0 | [+32.8, +39.2] | agent better |
| DQN[dqn_v3_bread_seed2] | ReorderPoint(s,Q) | +16.1 | [+14.9, +17.2] | agent better |
| DQN[dqn_v3_bread_seed2] | OrderUpTo(s,S) | +16.2 | [+15.0, +17.4] | agent better |
| DQN[dqn_v3_bread_seed2] | Weekday(s,Q) | +5.9 | [+3.9, +7.9] | agent better |
| DQN[dqn_v3_bread_seed2] | Weekday(s,S) | +3.9 | [+2.2, +5.7] | agent better |