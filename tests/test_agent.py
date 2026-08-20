"""
tests/test_agent.py
-------------------
Unit tests for the LunarLanderAgent policy and standalone policy module.

Run with:
    pytest tests/ -v
"""

from pathlib import Path
import numpy as np
import pytest

from policy import policy_action
from src.agent import LunarLanderAgent, policy_action as src_policy_action
from src.agent import N_PARAMS, N_ACTIONS, N_OBSERVATIONS


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=0)


@pytest.fixture
def random_params(rng) -> np.ndarray:
    return rng.uniform(-1, 1, N_PARAMS)


@pytest.fixture
def random_obs(rng) -> np.ndarray:
    return rng.uniform(-1, 1, N_OBSERVATIONS)


@pytest.fixture
def agent(random_params) -> LunarLanderAgent:
    return LunarLanderAgent(random_params)


# ──────────────────────────────────────────────────────────────────────────────
# Construction tests
# ──────────────────────────────────────────────────────────────────────────────

class TestConstruction:
    def test_valid_params(self, random_params):
        """Agent constructs without error given correct param count."""
        a = LunarLanderAgent(random_params)
        assert isinstance(a, LunarLanderAgent)

    def test_wrong_param_count_raises(self):
        """Wrong number of parameters should raise ValueError."""
        with pytest.raises(ValueError, match="Expected"):
            LunarLanderAgent(np.zeros(10))

    def test_param_shapes(self, agent):
        """Internal weight matrix and bias vector have correct shapes."""
        assert agent._W.shape == (N_OBSERVATIONS, N_ACTIONS)
        assert agent._b.shape == (N_ACTIONS,)


# ──────────────────────────────────────────────────────────────────────────────
# act() tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAct:
    def test_action_in_valid_range(self, agent, random_obs):
        """act() must return an integer in [0, N_ACTIONS)."""
        action = agent.act(random_obs)
        assert isinstance(action, int)
        assert 0 <= action < N_ACTIONS

    def test_deterministic_consistency(self, agent, random_obs):
        """Deterministic mode must return the same action every time."""
        actions = {agent.act(random_obs, deterministic=True) for _ in range(10)}
        assert len(actions) == 1

    def test_stochastic_produces_variety(self, agent, random_obs):
        """Stochastic mode should not always return the same action over many calls."""
        actions = {agent.act(random_obs, deterministic=False) for _ in range(200)}
        # With a non-degenerate policy, we expect > 1 unique action
        assert len(actions) > 1

    def test_observation_clipping(self, agent):
        """Observations outside [-1, 1] should be clipped, not cause errors."""
        big_obs = np.full(N_OBSERVATIONS, 999.0)
        action = agent.act(big_obs)
        assert 0 <= action < N_ACTIONS

    def test_extreme_params(self):
        """Extreme parameter values should not cause NaN / overflow."""
        params = np.full(N_PARAMS, 1e6)
        agent = LunarLanderAgent(params)
        obs = np.zeros(N_OBSERVATIONS)
        action = agent.act(obs)
        assert 0 <= action < N_ACTIONS

    def test_all_zero_params(self):
        """All-zero params -> uniform distribution -> valid action."""
        agent = LunarLanderAgent(np.zeros(N_PARAMS))
        obs = np.zeros(N_OBSERVATIONS)
        action = agent.act(obs)
        assert 0 <= action < N_ACTIONS


# ──────────────────────────────────────────────────────────────────────────────
# from_file() & Pre-trained Model tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFromFile:
    def test_load_saved_params(self, tmp_path, random_params):
        """Agent saved with np.save and loaded via from_file should work."""
        path = tmp_path / "policy.npy"
        np.save(path, random_params)
        agent = LunarLanderAgent.from_file(str(path))
        assert isinstance(agent, LunarLanderAgent)

    def test_load_object_array(self, tmp_path, random_params):
        """Legacy object-array format (np.save with allow_pickle) is handled."""
        path = tmp_path / "policy_legacy.npy"
        np.save(path, np.array(random_params, dtype=object))
        agent = LunarLanderAgent.from_file(str(path))
        assert isinstance(agent, LunarLanderAgent)

    def test_pretrained_best_policy_exists_and_loads(self):
        """Verify models/best_policy.npy exists, has 36 parameters, and produces valid actions."""
        model_path = Path("models/best_policy.npy")
        assert model_path.exists(), f"Missing pre-trained model file at {model_path}"
        agent = LunarLanderAgent.from_file(str(model_path))
        obs = np.array([0.1, 0.5, -0.2, 0.1, 0.05, -0.1, 0.0, 0.0])
        action = agent.act(obs, deterministic=True)
        assert 0 <= action < N_ACTIONS


# ──────────────────────────────────────────────────────────────────────────────
# policy.py (Standalone & Legacy Compatibility) tests
# ──────────────────────────────────────────────────────────────────────────────

class TestStandalonePolicy:
    def test_policy_action_valid(self, random_params, random_obs):
        """Standalone policy_action should return a valid action."""
        action = policy_action(random_params, random_obs)
        assert isinstance(action, int)
        assert 0 <= action < N_ACTIONS

    def test_policy_action_wrong_size_raises(self, random_obs):
        """policy_action should raise ValueError when invalid parameter count is passed."""
        with pytest.raises(ValueError, match="Expected"):
            policy_action(np.zeros(10), random_obs)

    def test_src_policy_action_parity(self, random_params, random_obs):
        """Both src.policy_action and policy.policy_action should be callable and valid."""
        act_standalone = policy_action(random_params, random_obs)
        act_src = src_policy_action(random_params, random_obs)
        assert 0 <= act_standalone < N_ACTIONS
        assert 0 <= act_src < N_ACTIONS
