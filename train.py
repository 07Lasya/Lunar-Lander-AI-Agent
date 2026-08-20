"""
train.py
--------
Trains the LunarLander-v2 policy using a hybrid
Particle Swarm Optimisation (PSO) + Tabu Search strategy.

Usage
-----
    python train.py                        # default settings
    python train.py --n-particles 60 --iterations 500 --seed 42

The best found parameter vector is saved to models/best_policy.npy.

Environment
-----------
Install extras for training:
    pip install gymnasium[box2d] tqdm
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
    from tqdm import trange
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Training dependencies missing. Run: pip install gymnasium[box2d] tqdm"
    ) from exc

from src.agent import LunarLanderAgent, N_PARAMS

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helper
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(params: np.ndarray, env: gym.Env, n_episodes: int = 5) -> float:
    """Return the mean total reward of the policy over *n_episodes* episodes."""
    agent = LunarLanderAgent(params)
    total = 0.0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
    return total / n_episodes


# ──────────────────────────────────────────────────────────────────────────────
# PSO core
# ──────────────────────────────────────────────────────────────────────────────

def pso_tabu(
    env: gym.Env,
    n_particles: int = 40,
    iterations: int = 300,
    n_eval_episodes: int = 5,
    tabu_tenure: int = 10,
    w: float = 0.5,
    c1: float = 1.5,
    c2: float = 1.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """
    Hybrid PSO + Tabu Search optimiser.

    PSO drives a swarm of parameter vectors toward high-reward regions; Tabu
    Search diversifies by temporarily banning recently visited best positions.

    Returns
    -------
    (best_params, best_score)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Initialise swarm
    positions  = rng.uniform(-1.0, 1.0, (n_particles, N_PARAMS))
    velocities = rng.uniform(-0.1, 0.1, (n_particles, N_PARAMS))

    personal_best_pos   = positions.copy()
    personal_best_score = np.full(n_particles, -np.inf)

    global_best_pos   = positions[0].copy()
    global_best_score = -np.inf

    tabu_list: list[np.ndarray] = []

    for iteration in trange(iterations, desc="PSO+Tabu", unit="iter"):
        for i in range(n_particles):
            score = evaluate(positions[i], env, n_eval_episodes)

            if score > personal_best_score[i]:
                personal_best_score[i] = score
                personal_best_pos[i]   = positions[i].copy()

            if score > global_best_score:
                # Check tabu list
                is_tabu = any(
                    np.linalg.norm(positions[i] - t) < 0.1 for t in tabu_list
                )
                if not is_tabu:
                    global_best_score = score
                    global_best_pos   = positions[i].copy()
                    tabu_list.append(global_best_pos.copy())
                    if len(tabu_list) > tabu_tenure:
                        tabu_list.pop(0)

        # Velocity + position update (standard PSO)
        r1 = rng.random((n_particles, N_PARAMS))
        r2 = rng.random((n_particles, N_PARAMS))
        velocities = (
            w  * velocities
            + c1 * r1 * (personal_best_pos - positions)
            + c2 * r2 * (global_best_pos   - positions)
        )
        positions = np.clip(positions + velocities, -5.0, 5.0)

        if (iteration + 1) % 50 == 0:
            print(f"  [iter {iteration+1:>4}] best score = {global_best_score:.2f}")

    return global_best_pos, global_best_score


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Lunar Lander policy via PSO+Tabu.")
    p.add_argument("--n-particles", type=int,   default=40,  help="Swarm size")
    p.add_argument("--iterations",  type=int,   default=300, help="PSO iterations")
    p.add_argument("--n-eval",      type=int,   default=5,   help="Episodes per fitness eval")
    p.add_argument("--seed",        type=int,   default=None,help="Random seed")
    p.add_argument("--output",      type=str,   default="models/best_policy.npy",
                   help="Path to save the best params")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    rng = np.random.default_rng(args.seed)
    env = gym.make("LunarLander-v2")

    print(f"Training  n_particles={args.n_particles}  iterations={args.iterations}  "
          f"seed={args.seed}")
    t0 = time.time()
    best_params, best_score = pso_tabu(
        env,
        n_particles=args.n_particles,
        iterations=args.iterations,
        n_eval_episodes=args.n_eval,
        rng=rng,
    )
    elapsed = time.time() - t0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, best_params)

    print(f"\n✅  Training complete in {elapsed:.1f}s")
    print(f"   Best score : {best_score:.2f}")
    print(f"   Saved to   : {out_path}")

    env.close()


if __name__ == "__main__":
    main()
