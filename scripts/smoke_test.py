"""Smoke test: env validity + baseline leaderboard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gymnasium.utils.env_checker import check_env

from envs import ShopInventoryEnv, default_policies, evaluate

EPISODES = 100


def main():
    env = ShopInventoryEnv()
    check_env(env, skip_render_check=True)
    print("check_env passed\n")
    print(f"observation_space: {env.observation_space}")
    print(f"action_space     : {env.action_space}\n")

    results = evaluate(env, default_policies(env), episodes=EPISODES, verbose=True)

    best = max(results, key=lambda k: results[k]["ret"].mean())
    print(f"\nbest baseline: {best}  ({results[best]['ret'].mean():.1f} per episode)")
    return results


if __name__ == "__main__":
    main()
