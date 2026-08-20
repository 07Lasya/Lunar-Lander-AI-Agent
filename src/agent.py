"""
agent.py
--------
Defines the linear softmax policy agent for the LunarLander-v2 environment.

The policy is parameterised by a weight matrix W (8×4) and a bias vector b (4,).
Given an 8-dimensional observation, it computes action probabilities via softmax
and samples a discrete action.

Typical Usage
-------------
    from src.agent import LunarLanderAgent

    import numpy as np
    agent = LunarLanderAgent.from_file("models/best_policy.npy")
    action = agent.act(observation)
"""

from __future__ import annotations

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

N_OBSERVATIONS = 8   # LunarLander-v2 observation space dimensionality
N_ACTIONS      = 4   # LunarLander-v2 discrete action space size
N_PARAMS       = N_OBSERVATIONS * N_ACTIONS + N_ACTIONS  # 36


# ──────────────────────────────────────────────────────────────────────────────
# Agent
# ──────────────────────────────────────────────────────────────────────────────

class LunarLanderAgent:
    """
    Linear softmax policy agent.

    Parameters
    ----------
    params : np.ndarray, shape (36,)
        Flat array of [weights (32,), biases (4,)].
    """

    def __init__(self, params: np.ndarray) -> None:
        params = np.asarray(params, dtype=np.float64).ravel()
        if params.size != N_PARAMS:
            raise ValueError(
                f"Expected {N_PARAMS} parameters, got {params.size}. "
                f"Layout: {N_OBSERVATIONS}×{N_ACTIONS} weights + {N_ACTIONS} biases."
            )
        self._W = params[:N_OBSERVATIONS * N_ACTIONS].reshape(N_OBSERVATIONS, N_ACTIONS)
        self._b = params[N_OBSERVATIONS * N_ACTIONS:]

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "LunarLanderAgent":
        """Load a saved parameter file (.npy) and return an agent instance."""
        raw = np.load(path, allow_pickle=True)
        # Handle object arrays (legacy save format)
        params = raw.item() if (raw.ndim == 0 or raw.size == 1) else raw
        return cls(params)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """
        Select an action given an observation.

        Parameters
        ----------
        observation : np.ndarray, shape (8,)
        deterministic : bool
            If True, pick the highest-probability action (greedy).
            If False (default), sample from the probability distribution.

        Returns
        -------
        int
            Discrete action in {0, 1, 2, 3}.
        """
        obs = np.clip(np.asarray(observation, dtype=np.float64), -1.0, 1.0)
        logits = obs @ self._W + self._b
        # Numerically stable softmax
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        if deterministic:
            return int(np.argmax(probs))
        return int(np.random.choice(N_ACTIONS, p=probs))

    # ------------------------------------------------------------------
    # Compatibility shim (legacy function API)
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return f"LunarLanderAgent(W={self._W.shape}, b={self._b.shape})"


# ──────────────────────────────────────────────────────────────────────────────
# Legacy functional API (kept for backward compatibility)
# ──────────────────────────────────────────────────────────────────────────────

def policy_action(params: np.ndarray, observation: np.ndarray) -> int:
    """
    Functional interface — wraps :class:`LunarLanderAgent`.

    .. deprecated::
        Prefer instantiating :class:`LunarLanderAgent` directly.
    """
    return LunarLanderAgent(params).act(observation)
