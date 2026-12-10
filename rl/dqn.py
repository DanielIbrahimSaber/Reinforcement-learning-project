"""DQN training for `ShopInventoryEnv`."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch import nn

from envs import ShopInventoryEnv, run_policy

from .config import DQNConfig, make_env
from .features import item_features
from .io_utils import write_csv
from .nets import FactoredQNet


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_items: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_items), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.dones[idx],
        )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class NStepBuffer:
    """Wraps a `ReplayBuffer` and stores n-step discounted returns.

    The lead time is 2 days, so a 1-step TD target has to propagate the effect of
    an order through several updates. n-step returns shorten that path.

    `episode_end` breaks the n-step accumulation at the end of an episode, while
    `terminal` (true only for real termination, never for the time limit) decides
    whether the target bootstraps.
    """

    def __init__(self, buffer: "ReplayBuffer", n: int, gamma: float):
        self.buffer = buffer
        self.n = n
        self.gamma = gamma
        self.queue = []

    def add(self, obs, action, reward, next_obs, terminal, episode_end):
        self.queue.append((obs, action, reward, next_obs, terminal))
        if episode_end:
            self._flush(episode_end=True)
        elif len(self.queue) == self.n:
            self._flush(episode_end=False)

    def _flush(self, episode_end: bool):
        q = self.queue
        if episode_end:
            for i in range(len(q)):
                ret = sum((self.gamma ** (k - i)) * q[k][2] for k in range(i, len(q)))
                self.buffer.add(q[i][0], q[i][1], ret, q[-1][3], q[-1][4])
            self.queue = []
        else:
            ret = sum((self.gamma ** k) * q[k][2] for k in range(self.n))
            self.buffer.add(q[0][0], q[0][1], ret, q[-1][3], q[-1][4])
            self.queue.pop(0)

    def flush(self):
        if self.queue:
            self._flush(episode_end=True)

    @property
    def size(self):
        return self.buffer.size

    def sample(self, batch_size, rng):
        return self.buffer.sample(batch_size, rng)


class DQNAgent:
    def __init__(self, env: ShopInventoryEnv, cfg: DQNConfig, device: str = "cpu"):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(device)
        self.n_items = env.n
        self.n_actions = env.n_levels
        self.obs_dim = int(np.prod(env.observation_space.shape))

        self.n_feats = item_features(env).shape[1] if cfg.item_features else 0
        self.item_feats = (
            torch.as_tensor(item_features(env), dtype=torch.float32, device=self.device)
            if cfg.item_features
            else None
        )

        self.q = FactoredQNet(
            self.n_items, env.max_lead, self.n_actions, cfg.hidden, n_feats=self.n_feats
        ).to(self.device)
        self.target = FactoredQNet(
            self.n_items, env.max_lead, self.n_actions, cfg.hidden, n_feats=self.n_feats
        ).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()

        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.rng = np.random.default_rng(cfg.seed)
        self.steps = 0

    # -- inference -------------------------------------------------------
    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """(n_items, n_actions) Q-values for one observation."""
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q(x, self.item_feats)[0].cpu().numpy()

    def greedy(self, obs: np.ndarray) -> np.ndarray:
        return self.q_values(obs).argmax(axis=1).astype(np.int64)

    def act(self, obs: np.ndarray, eps: float = 0.0) -> np.ndarray:
        if eps > 0 and self.rng.random() < eps:
            return self.rng.integers(0, self.n_actions, size=self.n_items, dtype=np.int64)
        return self.greedy(obs)

    # -- learning --------------------------------------------------------
    def update(self, batch) -> float:
        obs, actions, rewards, next_obs, dones = batch
        obs = torch.as_tensor(obs, device=self.device)
        next_obs = torch.as_tensor(next_obs, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        dones = torch.as_tensor(dones, device=self.device)

        # Q(s, a) = sum_i Q_i(s_i, a_i) -> gather the chosen level per item
        q_all = self.q(obs, self.item_feats)                    # (B, n, A)
        q_sa = q_all.gather(2, actions.unsqueeze(-1)).squeeze(-1).sum(dim=1)

        with torch.no_grad():
            # max over the product space factorises into per-item maxima
            if self.cfg.double:
                # Double DQN: online net picks the level, target net scores it
                next_actions = self.q(next_obs, self.item_feats).argmax(dim=2, keepdim=True)
                q_next = (
                    self.target(next_obs, self.item_feats).gather(2, next_actions).squeeze(-1).sum(dim=1)
                )
            else:
                q_next = self.target(next_obs, self.item_feats).max(dim=2).values.sum(dim=1)
            target = rewards + self.cfg.gamma * (1.0 - dones) * q_next

        loss = self.loss_fn(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()

        self.steps += 1
        if self.steps % self.cfg.target_sync == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())


class AgentPolicy:
    """Adapts a DQN agent to the `envs.baselines.Policy` interface."""

    def __init__(self, env, agent: DQNAgent, name: str = "DQN"):
        self.agent = agent
        self.name = name

    def reset(self):
        pass

    def act(self, obs, info):
        return self.agent.greedy(obs)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def estimate_reward_scale(env: ShopInventoryEnv, seed: int, n_steps: int = 2_000) -> float:
    """Std-dev of daily rewards under random actions; used to normalise rewards."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    rewards: List[float] = []
    for _ in range(n_steps):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        rewards.append(r)
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1_000_000_000)))
    scale = float(np.std(rewards))
    return scale if scale > 1e-6 else 1.0


def _epsilon(cfg: DQNConfig, episode: int) -> float:
    decay_episodes = max(1, int(cfg.eps_decay_frac * cfg.total_episodes))
    frac = min(1.0, episode / decay_episodes)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def train(
    cfg: DQNConfig,
    log: Callable[[str], None] = print,
    out_dir: Optional[Path] = None,
) -> Dict[str, object]:
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = make_env(cfg)
    eval_env = make_env(cfg)

    scale = cfg.reward_scale or estimate_reward_scale(env, cfg.seed)
    log(f"env: {env.n} item(s), obs_dim={int(np.prod(env.observation_space.shape))}, "
        f"n_actions={env.n_levels}, reward_scale={scale:.2f}")
    log(f"deep-ordered action space would be {env.n_levels ** env.n:.2e}; "
        f"factored head keeps it at {env.n * env.n_levels}")

    agent = DQNAgent(env, cfg)
    replay = ReplayBuffer(cfg.buffer_size, agent.obs_dim, env.n)
    buf = NStepBuffer(replay, cfg.n_step, cfg.gamma)
    rng = np.random.default_rng(cfg.seed)

    total_train_steps = max(1, cfg.total_episodes * cfg.horizon)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.opt, T_max=total_train_steps, eta_min=cfg.lr * cfg.lr_final_frac
    )
    best_eval, best_state = float("-inf"), None

    def payload(state):
        return {
            "model": state,
            "config": asdict(cfg),
            "reward_scale": scale,
            "env": {
                "n_items": env.n,
                "max_lead": env.max_lead,
                "n_levels": env.n_levels,
                "names": env.names,
            },
        }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    history: Dict[str, list] = {k: [] for k in ("episode", "return", "eps", "loss", "eval_return", "eval_fill")}
    obs, _ = env.reset(seed=cfg.seed)
    ep_return = 0.0
    ep_idx = 0
    t0 = time.time()

    while ep_idx < cfg.total_episodes:
        eps = _epsilon(cfg, ep_idx)
        action = agent.act(obs, eps)
        next_obs, reward, term, trunc, _ = env.step(action)
        done = term or trunc

        buf.add(obs, action, reward / scale, next_obs, term, done)
        ep_return += reward
        obs = next_obs

        loss = None
        if buf.size >= cfg.warmup_steps:
            loss = agent.update(buf.sample(cfg.batch_size, rng))
            scheduler.step()

        if done:
            last_return = ep_return
            history["episode"].append(ep_idx)
            history["return"].append(ep_return)
            history["eps"].append(eps)
            history["loss"].append(loss if loss is not None else float("nan"))
            ep_return = 0.0
            ep_idx += 1
            obs, _ = env.reset(seed=int(rng.integers(1_000_000_000)))

            if ep_idx % cfg.eval_every == 0 or ep_idx == cfg.total_episodes:
                metrics = run_policy(eval_env, AgentPolicy(eval_env, agent), cfg.eval_episodes, seed=cfg.seed + 10_000)
                ev_ret, ev_fill = float(metrics["ret"].mean()), float(metrics["fill"].mean())
                history["eval_return"].append((ep_idx, ev_ret))
                history["eval_fill"].append((ep_idx, ev_fill))
                if ev_ret > best_eval:
                    best_eval = ev_ret
                    best_state = {k: v.detach().clone() for k, v in agent.q.state_dict().items()}
                    if out_dir is not None:
                        # write immediately: long runs can be killed before the end
                        torch.save(payload(best_state), out_dir / "dqn_best.pt")
                lr_now = agent.opt.param_groups[0]["lr"]
                log(
                    f"ep {ep_idx:5d}/{cfg.total_episodes} | eps {eps:.2f} | lr {lr_now:.1e} | "
                    f"return(last) {last_return:9.1f} | loss {history['loss'][-1]:.4f} | "
                    f"eval return {ev_ret:9.1f} | best {best_eval:9.1f} | fill {ev_fill:.1%} | "
                    f"{time.time() - t0:.0f}s"
                )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # model first: the weights matter more than the logs
        torch.save(payload(agent.q.state_dict()), out_dir / "dqn.pt")
        if best_state is not None:
            torch.save(payload(best_state), out_dir / "dqn_best.pt")
            agent.q.load_state_dict(best_state)  # report / return the best checkpoint
        write_csv(out_dir / "history.csv", ["episode", "return", "eps", "loss"],
                  zip(history["episode"], history["return"], history["eps"], history["loss"]))
        write_csv(out_dir / "eval_history.csv", ["episode", "eval_return", "eval_fill"],
                  ((ep, r, fl) for (ep, r), (_, fl) in
                   zip(history["eval_return"], history["eval_fill"])))
        log(f"saved -> {out_dir} (best eval return {best_eval:.1f})")

    return {"agent": agent, "history": history, "reward_scale": scale, "env": env}
