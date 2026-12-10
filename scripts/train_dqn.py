"""Train a DQN agent on the shop inventory environment.

Examples
--------
    python scripts/train_dqn.py                       # single product "bread"
    python scripts/train_dqn.py --item milk --episodes 2000
    python scripts/train_dqn.py --n-items 50 --episodes 3000   # full catalogue
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl import DQNConfig, train


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--item", default="bread", help="product preset from rl.config.PRODUCTS ('none' for random items)")
    p.add_argument("--n-items", type=int, default=50, help="items in the random catalogue when --item none")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--horizon", type=int, default=90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-step", type=int, default=3)
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-frac", type=float, default=0.6)
    p.add_argument("--item-features", action="store_true",
                   help="give the network static product metadata (margin, shelf cost, ...)")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out", default=None, help="output directory (default runs/dqn_<item>_seed<seed>)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = DQNConfig()
    cfg = replace(
        cfg,
        item=None if args.item.lower() == "none" else args.item,
        n_items=args.n_items,
        total_episodes=args.episodes,
        horizon=args.horizon,
        seed=args.seed,
        lr=args.lr,
        gamma=args.gamma,
        hidden=args.hidden,
        batch_size=args.batch_size,
        n_step=args.n_step,
        double=not args.no_double,
        eps_end=args.eps_end,
        eps_decay_frac=args.eps_decay_frac,
        item_features=args.item_features,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
    )

    tag = cfg.item if cfg.item else f"random{cfg.n_items}"
    out_dir = Path(args.out) if args.out else Path("runs") / f"dqn_{tag}_seed{cfg.seed}"
    print(f"run -> {out_dir}\n", flush=True)

    train(cfg, out_dir=out_dir, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
