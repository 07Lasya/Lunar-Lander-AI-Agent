# 🚀 Lunar Lander AI Agent

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v2-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://github.com/YOUR_USERNAME/Lunar-Lander-AI-Agent/actions/workflows/ci.yml/badge.svg)

**A policy-gradient-free AI agent that safely lands the Lunar Module using Particle Swarm Optimisation (PSO) augmented with Tabu Search — achieving an 87% landing success rate.**

</div>

---

## 📑 Table of Contents

- [Overview](#overview)
- [Algorithm](#algorithm)
- [Results](#results)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Training](#training)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Roadmap](#-roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

`LunarLander-v2` (OpenAI Gymnasium) is a classic continuous-state, discrete-action control problem. The agent must fire its thrusters to land on a pad between two flags.

Rather than using backpropagation or policy gradients, this project frames the problem as a **black-box parameter optimisation** task:

1. Represent the policy as a **linear model** (weights W, biases b)
2. Use a hybrid **PSO + Tabu Search** swarm to maximise episode reward
3. The best parameter vector found is saved and loaded at inference time

This approach is compute-efficient (no GPU required), interpretable, and demonstrates mastery of metaheuristic optimisation.

---

## Algorithm

```
 Observation (8D)
       │
       ▼
 Linear: logits = obs @ W + b     (W: 8×4, b: 4)
       │
       ▼
 Softmax → action probabilities (4)
       │
       ▼
 Sample / argmax → discrete action ∈ {0,1,2,3}
```

The **PSO swarm** evolves a population of 36-dimensional parameter vectors (32 weights + 4 biases) toward higher mean episode reward. **Tabu Search** maintains a short-term memory of recently visited best positions to diversify the search and escape local optima.

👉 See [docs/algorithm.md](docs/algorithm.md) for the full mathematical breakdown.

---

## Results

| Metric | Value |
|---|---|
| Episodes evaluated | 1 000 |
| **Mean reward** | ~235 |
| **Landing success rate** | **87%** |
| Training time (CPU) | ~45 min |
| Parameters | 36 floats |

---

## Project Structure

```
Lunar-Lander-AI-Agent/
│
├── src/                        # Core library package
│   ├── __init__.py
│   └── agent.py                # LunarLanderAgent class (policy)
│
├── models/                     # Saved weight files (.npy)
│   └── best_policy.npy         # Pre-trained high-performing policy weights
│
├── tests/                      # Unit tests (pytest)
│   ├── __init__.py
│   └── test_agent.py
│
├── docs/
│   └── algorithm.md            # PSO + Tabu Search deep-dive
│
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI (test + lint)
│
├── train.py                    # Training script (PSO + Tabu Search)
├── evaluate.py                 # Evaluation / rendering script
├── policy.py                   # Standalone policy module & legacy compatibility
│
├── pyproject.toml              # Project metadata + tool config
├── requirements.txt            # Dependency list
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/Lunar-Lander-AI-Agent.git
cd Lunar-Lander-AI-Agent

# Core only (inference)
pip install numpy

# Full install (train + evaluate + tests)
pip install -e ".[dev]"
```

### 2. Run the agent in code

```python
import gymnasium as gym
from src.agent import LunarLanderAgent

agent = LunarLanderAgent.from_file("models/best_policy.npy")
env = gym.make("LunarLander-v2", render_mode="human")

obs, _ = env.reset()
done = False
total = 0.0

while not done:
    action = agent.act(obs)
    obs, r, term, trunc, _ = env.step(action)
    total += r
    done = term or trunc

print(f"Episode reward: {total:.2f}")
env.close()
```

Or using the standalone functional API in `policy.py`:

```python
import numpy as np
from policy import policy_action

params = np.load("models/best_policy.npy")
action = policy_action(params, obs)
```

---

## Training

```bash
# Default settings (40 particles, 300 iterations)
python train.py

# Custom settings
python train.py --n-particles 60 --iterations 500 --seed 42 --output models/my_policy.npy
```

```
Options:
  --n-particles INT    Swarm size (default: 40)
  --iterations  INT    PSO iterations (default: 300)
  --n-eval      INT    Episodes per fitness evaluation (default: 5)
  --seed        INT    Random seed for reproducibility
  --output      PATH   Where to save the best parameters
```

---

## Evaluation

```bash
# Headless (100 episodes, prints stats)
python evaluate.py --model models/best_policy.npy --episodes 100

# Visual rendering
python evaluate.py --model models/best_policy.npy --render

# Greedy (deterministic) policy
python evaluate.py --deterministic --episodes 50
```

---

## Testing

```bash
# All tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🗺️ Roadmap

| Planned Enhancement | Description |
|---|---|
| 🎥 **Demo GIF** | Screen recording of the agent landing, embedded in the README |
| 📓 **Jupyter notebook** | `notebooks/experiments.ipynb` — reward curves, ablations, visualisations |
| 📊 **Training convergence plot** | Mean reward vs. PSO iteration chart |
| 🌡️ **Hyperparameter sweep** | Systematic grid search over `n_particles`, `w`, `c1`, `c2` |
| 🧪 **Integration test** | End-to-end episode rollout test alongside existing unit tests |
| 🐳 **Docker / devcontainer** | One-command reproducible environment for all platforms |
| 🔢 **MLP policy** | Extend beyond linear to a shallow neural network policy |
| 📜 **Algorithm citations** | Link to original PSO and Tabu Search papers in `docs/algorithm.md` |

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on opening issues and pull requests.

---

## License

Distributed under the [MIT License](LICENSE).
