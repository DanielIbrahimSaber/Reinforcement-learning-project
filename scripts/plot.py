"""Plots for the report: learning curves and the policy leaderboard.

    python scripts/plot.py --run runs/dqn_bread_seed0 --out figures
    python scripts/plot.py --compare runs/dqn_bread_seed0 runs/ppo_bread_seed0
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import default_policies, evaluate
from rl import AgentPolicy, DQNAgent, DQNConfig, PPOAgent, PPOConfig
from scripts.compare import build_env  # noqa: E402  (same env reconstruction)


def read_csv(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def smooth(x, window=25):
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def plot_learning_curve(run_dir: Path, out: Path):
    hist = read_csv(run_dir / "history.csv")
    ev = read_csv(run_dir / "eval_history.csv") if (run_dir / "eval_history.csv").exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(hist["episode"], hist["return"], alpha=0.25, color="tab:blue", lw=0.8)
    ax1.plot(hist["episode"][: len(smooth(hist["return"]))], smooth(hist["return"]),
             color="tab:blue", lw=2, label="return (25-ep moving avg)")
    if ev is not None:
        ax1.plot(ev["episode"], ev["eval_return"], "o-", color="tab:red", ms=4, label="greedy eval")
    ax1.set_xlabel("episode")
    ax1.set_ylabel("return per 90-day episode")
    ax1.set_title("Learning curve")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(hist["episode"][: len(smooth(hist["loss"]))], smooth(hist["loss"]),
             color="tab:orange", lw=1.5)
    ax2.set_xlabel("episode")
    ax2.set_ylabel("TD loss (reward-scaled)")
    ax2.set_title("Training loss")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def load(path: Path):
    import torch

    blob = torch.load(path, map_location="cpu", weights_only=False)
    algo = "ppo" if "total_steps" in blob["config"] else "dqn"
    if algo == "dqn":
        cfg = DQNConfig(**blob["config"])
        env = build_env(cfg.item, cfg)
        ag = DQNAgent(env, cfg)
        ag.q.load_state_dict(blob["model"])
        ag.q.eval()
        return env, ag, "DQN"
    cfg = PPOConfig(**blob["config"])
    env = build_env(cfg.item, cfg)
    ag = PPOAgent(env, cfg)
    ag.net.load_state_dict(blob["model"])
    ag.net.eval()
    return env, ag, "PPO"


def plot_comparison(run_dirs, out: Path, episodes=200):
    from scripts.compare import STRONG_BASELINES

    env = None
    policies = []
    for d in run_dirs:
        d = Path(d)
        ckpt = next(
            (d / name for name in ("ppo.pt", "dqn_best.pt", "dqn.pt") if (d / name).exists()), None
        )
        if ckpt is None:
            raise FileNotFoundError(f"no checkpoint in {d}")
        env, ag, name = load(ckpt)
        # one bar per seed: the label must be unique or the dict key collides
        label = f"{name} ({d.name.replace('dqn_v3_bread_', '')})"
        policies.append(AgentPolicy(env, ag, name=label))

    policies = default_policies(env) + [cls(env, **kw) for cls, kw in STRONG_BASELINES] + policies
    results = evaluate(env, policies, episodes=episodes, seed=42, verbose=False)
    # NoOrder is a lower bound (-1000) and squashes the interesting region
    no_order = results.pop("NoOrder", None)
    order = sorted(results, key=lambda k: results[k]["ret"].mean())

    fig, ax = plt.subplots(figsize=(9, 5))
    means = [results[k]["ret"].mean() for k in order]
    errs = [results[k]["ret"].std() / np.sqrt(episodes) for k in order]
    colors = ["tab:red" if k.startswith("DQN") or k.startswith("PPO") else "tab:gray" for k in order]
    ax.barh(order, means, xerr=errs, color=colors, capsize=3)
    for i, v in enumerate(means):
        ax.text(v, i, f" {v:,.0f}", va="center", fontsize=8)
    ax.set_xlabel("return per 90-day episode (mean ± SE)")
    ax.set_title("Policy comparison")
    ax.grid(axis="x", alpha=0.3)
    if no_order is not None:
        ax.text(
            0.99, 0.02,
            f"off-scale: NoOrder {no_order['ret'].mean():,.0f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="tab:gray",
        )
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    for k in reversed(order):
        print(f"  {k:<34}{results[k]['ret'].mean():9.1f}  fill {results[k]['fill'].mean():.1%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="single run directory for the learning curve")
    p.add_argument("--compare", nargs="+", default=None, help="run directories to compare")
    p.add_argument("--out", default="figures")
    p.add_argument("--episodes", type=int, default=200)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.run:
        plot_learning_curve(Path(args.run), out_dir / "learning_curve.png")
    if args.compare:
        plot_comparison(args.compare, out_dir / "policy_comparison.png", args.episodes)


if __name__ == "__main__":
    main()
