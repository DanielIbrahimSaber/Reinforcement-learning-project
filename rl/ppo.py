"""PPO training for `ShopInventoryEnv` (comparison arm for the proposal)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from envs import ShopInventoryEnv, run_policy

from .config import make_env
from .dqn import AgentPolicy, estimate_reward_scale
from .nets import ActorCritic


@dataclass
class PPOConfig:
    # environment
    item: Optional[str] = "bread"
    n_items: int = 50
    item_seed: int = 0
    horizon: int = 90
    n_levels: int = 15

    # optimisation
    total_steps: int = 135_000
    n_steps: int = 2_048  # rollout length before each update
    epochs: int = 10
    minibatch: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128

    eval_every: int = 20_000
    eval_episodes: int = 20
    seed: int = 0
    reward_scale: Optional[float] = None


class _Rollout:
    def __init__(self, capacity: int, obs_dim: int, n_items: int):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_items), dtype=np.int64)
        self.logp = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.bootstrap = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0

    def add(self, obs, action, logp, reward, done, value, bootstrap=0.0):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.logp[i] = logp
        self.rewards[i] = reward
        self.dones[i] = float(done)
        self.values[i] = value
        self.bootstrap[i] = bootstrap
        self.ptr += 1

    def reset(self):
        self.ptr = 0


class PPOAgent:
    def __init__(self, env: ShopInventoryEnv, cfg: PPOConfig, device: str = "cpu"):
        self.env = env
        self.cfg = cfg
        self.device = torch.device(device)
        self.n_items = env.n
        self.n_actions = env.n_levels
        self.obs_dim = int(np.prod(env.observation_space.shape))

        self.net = ActorCritic(self.n_items, env.max_lead, self.n_actions, cfg.hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.rng = np.random.default_rng(cfg.seed)

    @torch.no_grad()
    def _dist_and_value(self, obs: np.ndarray):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.net(x)
        return Categorical(logits=logits[0]), float(value.item())

    @torch.no_grad()
    def sample(self, obs: np.ndarray):
        dist, value = self._dist_and_value(obs)
        action = dist.sample().cpu().numpy().astype(np.int64)
        logp = float(dist.log_prob(torch.as_tensor(action, device=self.device)).sum().item())
        return action, logp, value

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> np.ndarray:
        dist, _ = self._dist_and_value(obs)
        return dist.probs.argmax(dim=-1).cpu().numpy().astype(np.int64)

    def evaluate_actions(self, obs, actions):
        logits, value = self.net(obs)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(actions).sum(dim=1)
        entropy = dist.entropy().sum(dim=1)
        return logp, entropy, value

    def update(self, roll: _Rollout, last_value: float) -> Dict[str, float]:
        cfg = self.cfg
        n = roll.ptr
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            if roll.dones[t]:
                # true terminal -> 0; time-limit truncation -> bootstrapped V(s_T)
                next_val = roll.bootstrap[t]
                nonterminal = 0.0
            else:
                next_val = last_value if t == n - 1 else roll.values[t + 1]
                nonterminal = 1.0
            delta = roll.rewards[t] + cfg.gamma * next_val - roll.values[t]
            last_gae = delta + cfg.gamma * cfg.lam * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + roll.values[:n]

        obs = torch.as_tensor(roll.obs[:n], device=self.device)
        actions = torch.as_tensor(roll.actions[:n], device=self.device)
        old_logp = torch.as_tensor(roll.logp[:n], device=self.device)
        adv_t = torch.as_tensor(adv, device=self.device)
        ret_t = torch.as_tensor(returns, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        idx_all = np.arange(n)
        for _ in range(cfg.epochs):
            self.rng.shuffle(idx_all)
            for start in range(0, n, cfg.minibatch):
                idx = torch.as_tensor(idx_all[start : start + cfg.minibatch], device=self.device)
                logp, entropy, value = self.evaluate_actions(obs[idx], actions[idx])
                ratio = torch.exp(logp - old_logp[idx])

                a = adv_t[idx]
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * a
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(value, ret_t[idx])
                entropy_loss = -entropy.mean()

                loss = policy_loss + cfg.vf_coef * value_loss + cfg.ent_coef * entropy_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - (logp - old_logp[idx])).mean().item()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.mean().item())
                stats["kl"] += approx_kl

        n_updates = cfg.epochs * max(1, int(np.ceil(n / cfg.minibatch)))
        return {k: v / n_updates for k, v in stats.items()}


class StochasticPolicy:
    """PPO's own (sampled) policy, for comparison against the greedy mode."""

    name = "PPO (sampled)"

    def __init__(self, env, agent):
        self.agent = agent

    def reset(self):
        pass

    def act(self, obs, info):
        return self.agent.sample(obs)[0]


def train_ppo(
    cfg: PPOConfig,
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

    agent = PPOAgent(env, cfg)
    roll = _Rollout(cfg.n_steps, agent.obs_dim, env.n)
    rng = np.random.default_rng(cfg.seed)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def payload(state):
        return {
            "model": state,
            "config": asdict(cfg),
            "reward_scale": scale,
            "env": {"n_items": env.n, "max_lead": env.max_lead,
                    "n_levels": env.n_levels, "names": env.names},
        }

    best_greedy, best_state = float("-inf"), None
    obs, _ = env.reset(seed=cfg.seed)
    ep_return = 0.0
    total_steps = 0
    next_eval = cfg.eval_every
    t0 = time.time()
    history: List[dict] = []

    while total_steps < cfg.total_steps:
        roll.reset()
        while roll.ptr < cfg.n_steps:
            action, logp, value = agent.sample(obs)
            next_obs, reward, term, trunc, _ = env.step(action)
            done = term or trunc
            bootstrap = 0.0
            if trunc:  # time limit: bootstrap from V(s_T) instead of treating s_T as terminal
                _, bootstrap = agent._dist_and_value(next_obs)
            roll.add(obs, action, logp, reward / scale, done, value, bootstrap)
            ep_return += reward
            total_steps += 1
            obs = next_obs
            if done:
                obs, _ = env.reset(seed=int(rng.integers(1_000_000_000)))
                ep_return = 0.0
                if total_steps >= next_eval:
                    greedy = run_policy(
                        eval_env, AgentPolicy(eval_env, agent), cfg.eval_episodes, seed=cfg.seed + 10_000
                    )
                    sampled = run_policy(
                        eval_env, StochasticPolicy(eval_env, agent), cfg.eval_episodes, seed=cfg.seed + 10_000
                    )
                    ev_ret, ev_fill = float(greedy["ret"].mean()), float(greedy["fill"].mean())
                    st_ret = float(sampled["ret"].mean())
                    history.append({"step": total_steps, "eval_return": ev_ret,
                                    "eval_return_sampled": st_ret, "eval_fill": ev_fill})
                    if ev_ret > best_greedy:
                        best_greedy = ev_ret
                        best_state = {k: v.detach().clone() for k, v in agent.net.state_dict().items()}
                        if out_dir is not None:
                            torch.save(payload(best_state), out_dir / "ppo_best.pt")
                    log(f"step {total_steps:7d}/{cfg.total_steps} | greedy {ev_ret:9.1f} "
                        f"(best {best_greedy:9.1f}) | sampled {st_ret:9.1f} | "
                        f"fill {ev_fill:.1%} | {time.time() - t0:.0f}s")
                    next_eval += cfg.eval_every

        _, last_value = agent._dist_and_value(obs)
        stats = agent.update(roll, last_value)
        log(f"  update @ {total_steps:7d} | ploss {stats['policy_loss']:+.4f} | "
            f"vloss {stats['value_loss']:.2f} | ent {stats['entropy']:.3f} | kl {stats['kl']:+.4f}")

    if out_dir is not None:
        torch.save(payload(agent.net.state_dict()), out_dir / "ppo.pt")
        if best_state is not None:
            torch.save(payload(best_state), out_dir / "ppo_best.pt")
            agent.net.load_state_dict(best_state)  # return / report the best checkpoint
        log(f"saved -> {out_dir} (best greedy eval {best_greedy:.1f})")

    return {"agent": agent, "history": history, "reward_scale": scale, "env": env}
