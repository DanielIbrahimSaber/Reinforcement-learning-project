"""Train a PPO agent on the shop inventory environment (comparison arm)."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl import PPOConfig, train_ppo


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--item", default="bread")
    p.add_argument("--n-items", type=int, default=50)
    p.add_argument("--steps", type=int, default=135_000)
    p.add_argument("--horizon", type=int, default=90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = replace(
        PPOConfig(),
        item=None if args.item.lower() == "none" else args.item,
        n_items=args.n_items,
        total_steps=args.steps,
        horizon=args.horizon,
        seed=args.seed,
        lr=args.lr,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        hidden=args.hidden,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
    )
    tag = cfg.item if cfg.item else f"random{cfg.n_items}"
    out_dir = Path(args.out) if args.out else Path("runs") / f"ppo_{tag}_seed{cfg.seed}"
    print(f"run -> {out_dir}\n", flush=True)
    train_ppo(cfg, out_dir=out_dir, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
