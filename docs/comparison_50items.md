# Policy comparison

100 episodes of 90 days, 50 item(s), seed 42.

| Policy | Return | ±std | Fill rate | Avg stock | Orders/ep | Stockout days |
|---|---:|---:|---:|---:|---:|---:|
| ReorderPoint(s,Q) | 189108.7 | 1194.8 | 99.3% | 2134 | 927.1 | 29.6% |
| OrderUpTo(s,S) | 188620.5 | 1204.3 | 99.4% | 2247 | 835.0 | 28.4% |
| Weekday(s,S) | 187385.7 | 1209.5 | 98.4% | 2049 | 707.7 | 77.5% |
| Weekday(s,Q) | 187164.0 | 1244.9 | 98.4% | 2065 | 701.2 | 77.4% |
| DQN[dqn_v3_random50_seed0] | 186325.8 | 1213.5 | 99.1% | 2066 | 1562.1 | 48.2% |
| DQN[dqn_v4_random50_feat_seed0] | 185549.2 | 1244.0 | 98.9% | 2424 | 1128.5 | 55.7% |
| FixedOrder(every 3d) | 181958.2 | 1452.8 | 98.0% | 2089 | 1500.0 | 74.4% |
| FixedOrder(every 7d) | 176968.9 | 1502.6 | 95.9% | 2345 | 650.0 | 78.7% |
| Random | 152822.4 | 1262.2 | 99.5% | 5216 | 4160.8 | 5.2% |
| NoOrder | -138245.4 | 859.8 | 3.3% | 18 | 0.0 | 98.9% |

## Paired differences

Mean per-episode difference against each baseline, with a 95% CI.

| Agent | vs | diff | 95% CI | verdict |
|---|---|---:|---|---|
| DQN[dqn_v3_random50_seed0] | Random | +33503.4 | [+33414.2, +33592.6] | agent better |
| DQN[dqn_v3_random50_seed0] | NoOrder | +324571.1 | [+324225.4, +324916.9] | agent better |
| DQN[dqn_v3_random50_seed0] | FixedOrder(every 3d) | +4367.6 | [+4172.8, +4562.5] | agent better |
| DQN[dqn_v3_random50_seed0] | FixedOrder(every 7d) | +9356.9 | [+9104.7, +9609.0] | agent better |
| DQN[dqn_v3_random50_seed0] | ReorderPoint(s,Q) | -2782.9 | [-2855.9, -2709.9] | baseline better |
| DQN[dqn_v3_random50_seed0] | OrderUpTo(s,S) | -2294.7 | [-2364.6, -2224.8] | baseline better |
| DQN[dqn_v3_random50_seed0] | Weekday(s,Q) | -838.2 | [-954.9, -721.5] | baseline better |
| DQN[dqn_v3_random50_seed0] | Weekday(s,S) | -1059.9 | [-1177.5, -942.4] | baseline better |
| DQN[dqn_v4_random50_feat_seed0] | Random | +32726.9 | [+32644.5, +32809.3] | agent better |
| DQN[dqn_v4_random50_feat_seed0] | NoOrder | +323794.6 | [+323444.9, +324144.3] | agent better |
| DQN[dqn_v4_random50_feat_seed0] | FixedOrder(every 3d) | +3591.1 | [+3380.6, +3801.5] | agent better |
| DQN[dqn_v4_random50_feat_seed0] | FixedOrder(every 7d) | +8580.3 | [+8317.8, +8842.9] | agent better |
| DQN[dqn_v4_random50_feat_seed0] | ReorderPoint(s,Q) | -3559.4 | [-3631.0, -3487.9] | baseline better |
| DQN[dqn_v4_random50_feat_seed0] | OrderUpTo(s,S) | -3071.3 | [-3142.9, -2999.7] | baseline better |
| DQN[dqn_v4_random50_feat_seed0] | Weekday(s,Q) | -1614.7 | [-1746.1, -1483.4] | baseline better |
| DQN[dqn_v4_random50_feat_seed0] | Weekday(s,S) | -1836.5 | [-1962.8, -1710.2] | baseline better |