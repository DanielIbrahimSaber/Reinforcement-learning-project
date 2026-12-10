# Reinforcement-learning-project

Reinforcement-learning inventory replenishment: a shop chooses how many units of
each product to order every day, orders arrive after a lead time, demand is random
(with weekday seasonality) and unmet demand is lost.

## Layout

```
envs/                  environment + baselines (extracted from environment.ipynb)
  shop_env.py          ShopInventoryEnv, Item, random_items
  baselines.py         Random / NoOrder / FixedOrder / (s,Q) / (s,S)
  extra_baselines.py   weekday-aware (s,Q) and (s,S) strong references
  evaluate.py          run_policy + evaluate harness
rl/
  config.py            DQNConfig + product presets (PRODUCTS)
  nets.py              FactoredQNet (per-item heads, shared trunk), ActorCritic
  dqn.py               ReplayBuffer/NStepBuffer, DQNAgent, train()
  ppo.py               PPOAgent, train_ppo()
  io_utils.py          CSV writes that survive OneDrive file locks
scripts/
  smoke_test.py        env validity check + baseline leaderboard
  tune_baselines.py    grid-search the classical policies
  train_dqn.py         train an agent
  train_ppo.py         train the PPO comparison arm
  compare.py           agent vs classical baselines on identical seeds
  multiseed.py         several seeds, for error bars
  plot.py              learning curve + policy leaderboard figures
environment.ipynb      original notebook from the environment owner
docs/RESULTS.md        measured numbers and what is still open
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch        # only needed for training
```

## Run

```powershell
# sanity check the environment and reproduce the baseline table
python scripts/smoke_test.py

# train on the single-product scenario (bread)
python scripts/train_dqn.py --episodes 1500

# train on the full 50-item catalogue
python scripts/train_dqn.py --item none --n-items 50 --episodes 3000

# compare a checkpoint against all baselines on the same seeds
python scripts/compare.py --ckpt runs/dqn_bread_seed0/dqn.pt --episodes 200
```

## Design notes

- **Action space.** The raw space is `MultiDiscrete([15] * n)`, i.e. `15^n`
  joint actions. `FactoredQNet` models `Q(s,a) = sum_i Q_i(s_i, a_i)`, which is
  exact for the greedy action and keeps the output at `n * 15`. A single product
  therefore reduces to a plain DQN over 15 actions.
- **Scope.** The proposal targets one store and a single product (2-3 if time
  permits); the environment defaults to 50. Train on `--item bread` and use the
  50-item catalogue as a scalability demo.
- **Reward scale.** Daily rewards are O(10^3) per episode, so `train()` divides
  them by the standard deviation of random-policy daily rewards before storing
  them. The evaluator always uses the real reward.
- **Random is not a weak baseline.** The capacity cap makes random ordering flood
  the shelves, so it reaches ~99% fill rate. Report this honestly; the (s,Q)
  policy is the one to beat.
