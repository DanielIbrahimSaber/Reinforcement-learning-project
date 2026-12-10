"""Learning-side invariants: shapes, updates, truncation handling."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl import DQNConfig, DQNAgent, PPOAgent, PPOConfig, make_env
from rl.dqn import ReplayBuffer
from rl.ppo import _Rollout


def test_factored_greedy_is_exact():
    """argmax over the product space equals per-item argmax on the sum."""
    env = make_env(DQNConfig(item=None, n_items=3))
    agent = DQNAgent(env, DQNConfig(item=None, n_items=3))
    obs, _ = env.reset(seed=0)
    q = agent.q_values(obs)  # (3, 15)
    greedy = agent.greedy(obs)
    # brute-force over all 15^3 joint actions
    best, best_val = None, -np.inf
    for a0 in range(env.n_levels):
        for a1 in range(env.n_levels):
            for a2 in range(env.n_levels):
                v = q[0, a0] + q[1, a1] + q[2, a2]
                if v > best_val:
                    best_val, best = v, (a0, a1, a2)
    assert tuple(int(x) for x in greedy) == best
    assert np.isclose(q[0, best[0]] + q[1, best[1]] + q[2, best[2]], best_val)


def test_dqn_update_moves_parameters():
    cfg = DQNConfig(item="bread")
    env = make_env(cfg)
    agent = DQNAgent(env, cfg)
    before = agent.q.head.weight.detach().clone()

    buf = ReplayBuffer(500, agent.obs_dim, env.n)
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        act = rng.integers(0, env.n_levels, size=env.n)
        nxt, r, term, trunc, _ = env.step(act)
        buf.add(obs, act, r / 10.0, nxt, term)
        obs = nxt if not (term or trunc) else env.reset(seed=1)[0]

    loss = agent.update(buf.sample(64, rng))
    assert np.isfinite(loss) and loss >= 0
    assert not torch.equal(before, agent.q.head.weight), "update must change the weights"


def test_truncation_bootstraps_in_dqn():
    """A truncated transition must be stored as non-terminal."""
    # verified indirectly: `train` passes done=term; here we check the env contract
    env = make_env(DQNConfig(item="bread", horizon=5))
    env.reset(seed=0)
    for _ in range(5):
        _, _, term, trunc, _ = env.step(np.zeros(env.n, dtype=np.int64))
    assert trunc and not term, "episode must end by truncation, never by termination"


def test_nstep_return_math():
    from rl.dqn import NStepBuffer

    class Recorder:
        def __init__(self):
            self.items = []
            self.size = 0

        def add(self, obs, action, reward, next_obs, done):
            self.items.append((obs, action, reward, next_obs, done))

        def sample(self, *a):
            raise AssertionError

    rec = Recorder()
    ns = NStepBuffer(rec, n=3, gamma=0.5)
    for t in range(5):
        ns.add(t, t, 1.0, t + 1, terminal=False, episode_end=False)

    # 5 transitions with n=3 -> 3 emitted (t=0,1,2)
    assert len(rec.items) == 3, len(rec.items)
    assert np.isclose(rec.items[0][2], 1 + 0.5 + 0.25), rec.items[0][2]
    assert rec.items[0][3] == 3  # target state is n steps ahead
    assert rec.items[0][4] is False

    # episode end flushes the remaining partial returns
    ns.add(5, 5, 1.0, 6, terminal=False, episode_end=True)
    assert len(ns.queue) == 0
    assert np.isclose(rec.items[-1][2], 1.0)  # last transition, single step


def test_nstep_terminal_flag():
    from rl.dqn import NStepBuffer

    class Recorder:
        def __init__(self):
            self.items = []
            self.size = 0

        def add(self, obs, action, reward, next_obs, done):
            self.items.append((obs, action, reward, next_obs, done))

        def sample(self, *a):
            raise AssertionError

    rec = Recorder()
    ns = NStepBuffer(rec, n=3, gamma=0.9)
    ns.add(0, 0, 1.0, 1, terminal=False, episode_end=False)
    ns.add(1, 0, 1.0, 2, terminal=True, episode_end=True)  # real terminal
    assert rec.items[-1][4] is True, "terminal flag must reach the replay buffer"


def test_item_features_change_the_policy():
    """Two items with the same state but different economics must be distinguishable."""
    from rl.features import item_features

    base = make_env(DQNConfig(item=None, n_items=2))
    feats = item_features(base)
    assert feats.shape == (2, 6)
    assert np.isfinite(feats).all()

    # same normalised state for both items, different economics
    env = make_env(DQNConfig(item=None, n_items=2))
    e = env.unwrapped
    e.price[1] = e.price[1] * 3.0  # much fatter margin on item 1
    agent = DQNAgent(env, DQNConfig(item=None, n_items=2, item_features=True))
    obs = np.zeros(env.observation_space.shape, dtype=np.float32)
    obs[-1] = 1.0
    q = agent.q_values(obs)
    assert q.shape == (2, env.n_levels)
    assert not np.allclose(q[0], q[1]), "item features must let the two heads differ"


def test_no_features_keeps_the_original_shape():
    env = make_env(DQNConfig(item="bread"))
    agent = DQNAgent(env, DQNConfig(item="bread"))
    assert agent.n_feats == 0 and agent.item_feats is None
    obs, _ = env.reset(seed=0)
    assert agent.q_values(obs).shape == (1, env.n_levels)


def test_ppo_update_is_stable():
    cfg = PPOConfig(item="bread")
    env = make_env(cfg)
    agent = PPOAgent(env, cfg)
    roll = _Rollout(256, agent.obs_dim, env.n)
    obs, _ = env.reset(seed=0)
    while roll.ptr < 256:
        act, logp, value = agent.sample(obs)
        nxt, r, term, trunc, _ = env.step(act)
        boot = agent._dist_and_value(nxt)[1] if trunc else 0.0
        roll.add(obs, act, logp, r / 10.0, term, value, boot)
        obs = nxt if not (term or trunc) else env.reset(seed=1)[0]

    stats = agent.update(roll, 0.0)
    assert all(np.isfinite(v) for v in stats.values())
    assert abs(stats["kl"]) < 0.1, f"early-update KL should be small, got {stats['kl']}"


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
