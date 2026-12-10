"""Evaluate checkpoints against every baseline and emit a markdown table.

All policies are scored on the same episode seeds, so the per-episode differences
are paired and the confidence intervals are meaningful.

    python scripts/report_table.py --ckpt runs/dqn_v3_bread_seed0/dqn_best.pt
    python scripts/report_table.py --ckpt runs/a/dqn_best.pt runs/b/dqn_best.pt \
        --out docs/comparison.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import default_policies, evaluate
from rl import AgentPolicy
from scripts.compare import STRONG_BASELINES, load_agent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    env = None
    agents = []
    for ck in args.ckpt:
        env, agent, name = load_agent(ck)
        label = name if len(args.ckpt) == 1 else f"{name}[{Path(ck).parent.name}]"
        agents.append(AgentPolicy(env, agent, name=label))

    policies = default_policies(env) + [cls(env, **kw) for cls, kw in STRONG_BASELINES] + agents
    res = evaluate(env, policies, episodes=args.episodes, seed=args.seed, verbose=False)

    lines = []
    lines.append(f"# Policy comparison\n")
    lines.append(f"{args.episodes} episodes of {env.horizon} days, {env.n} item(s), seed {args.seed}.\n")
    lines.append("| Policy | Return | ±std | Fill rate | Avg stock | Orders/ep | Stockout days |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in sorted(res, key=lambda k: -res[k]["ret"].mean()):
        m = res[name]
        lines.append(
            f"| {name} | {m['ret'].mean():.1f} | {m['ret'].std():.1f} | {m['fill'].mean():.1%} "
            f"| {m['stock'].mean():.0f} | {m['orders'].mean():.1f} | {m['so'].mean():.1%} |"
        )

    lines.append("\n## Paired differences\n")
    lines.append("Mean per-episode difference against each baseline, with a 95% CI.\n")
    baselines = [p.name for p in policies if not isinstance(p, AgentPolicy)]
    lines.append("| Agent | vs | diff | 95% CI | verdict |")
    lines.append("|---|---|---:|---|---|")
    for ag in agents:
        for base in baselines:
            d = res[ag.name]["ret"] - res[base]["ret"]
            mean = d.mean()
            ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
            lo, hi = mean - ci, mean + ci
            verdict = "agent better" if lo > 0 else ("baseline better" if hi < 0 else "no difference")
            lines.append(f"| {ag.name} | {base} | {mean:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {verdict} |")

    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
