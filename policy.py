"""
policy.py
---------
Softmax policy implementation for the LunarLander-v2 environment.

Provides a functional policy interface compatible with linear parameter vectors
(32 weights + 4 biases), as well as seamless integration with LunarLanderAgent.

Usage:
------
    import numpy as np
    from policy import policy_action

    params = np.load("models/best_policy.npy")
    obs = np.array([0.0, 1.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    action = policy_action(params, obs)
"""

from __future__ import annotations

import numpy as np


def policy_action(params: np.ndarray, observation: np.ndarray) -> int:
    """
    Selects an action using a softmax policy based on a linear model.

    Parameters
    ----------
    params : np.ndarray
        Parameter vector containing 36 elements (32 weights for 8x4 matrix + 4 biases).
    observation : np.ndarray
        8-dimensional observation vector from LunarLander-v2.

    Returns
    -------
    int
        Discrete action in {0, 1, 2, 3}.
    """
    # Ensure parameter size is correct (32 weights + 4 biases)
    expected_size = 32 + 4
    if isinstance(params, np.ndarray) and params.size == 1:
        params = params.item()  # Extract stored object if necessary

    params = np.asarray(params, dtype=np.float64).ravel()
    if params.size != expected_size:
        raise ValueError(f"ERROR: Expected {expected_size} parameters, but got {params.size}.")

    # Reshape: First 32 elements -> weights (8x4), Last 4 elements -> biases
    weights = params[:32].reshape(8, 4)
    b = params[32:]

    # Clip observation values to [-1, 1] for numerical stability
    observation = np.clip(np.asarray(observation, dtype=np.float64), -1.0, 1.0)

    logits = np.dot(observation, weights) + b

    # Numerically stable softmax
    max_logit = np.max(logits)
    exp_logits = np.exp(logits - max_logit)
    probabilities = exp_logits / np.sum(exp_logits)

    action = int(np.random.choice(4, p=probabilities))

    return action
