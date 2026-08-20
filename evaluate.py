"""
evaluate.py
-----------
Run and render the trained LunarLander-v2 agent.

Usage
-----
    # Visual rendering (requires a display)
    python evaluate.py --model models/best_policy.npy --episodes 10 --render

    # Headless evaluation (CI / server)
    python evaluate.py --model models/best_policy.npy --episodes 100

    # Greedy (deterministic) policy
    python evaluate.py --model models/best_policy.npy --deterministic

Dependencies
------------
    pip install gymnasium[box2d]
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Evaluation requires gymnasium. Run: pip install gymnasium[box2d]"
    ) from exc

from src.agent import LunarLanderAgent


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the Lunar Lander AI agent.")
    p.add_argument(
        "--model", type=str, default="models/best_policy.npy",
        help="Path to the .npy parameter file",
    )
    p.add_argument("--episodes",     type=int,  default=20,    help="Number of episodes")
    p.add_argument("--render",       action="store_true",       help="Render visually")
    p.add_argument("--deterministic",action="store_true",       help="Greedy action selection")
    p.add_argument("--seed",         type=int,  default=None,  help="Random seed")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run `python train.py` to train a new model, or verify the file path."
        )

    agent = LunarLanderAgent.from_file(str(model_path))
    render_mode = "human" if args.render else None
    env = gym.make("LunarLander-v2", render_mode=render_mode)

    if args.seed is not None:
        np.random.seed(args.seed)

    episode_rewards: list[float] = []
    successes = 0

    print(f"Evaluating {args.episodes} episodes  |  deterministic={args.deterministic}")
    print("-" * 55)

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.act(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated

        episode_rewards.append(total_reward)
        landed = total_reward >= 200
        if landed:
            successes += 1
        status = "✅ LANDED" if landed else "💥 CRASHED"
        print(f"  Episode {ep:>3}  reward={total_reward:>8.2f}  {status}")

    env.close()

    mean   = statistics.mean(episode_rewards)
    stdev  = statistics.stdev(episode_rewards) if len(episode_rewards) > 1 else 0.0
    sr     = successes / args.episodes * 100

    print("-" * 55)
    print(f"  Mean reward   : {mean:.2f} ± {stdev:.2f}")
    print(f"  Success rate  : {sr:.1f}%  ({successes}/{args.episodes} landed)")


if __name__ == "__main__":
    main()
