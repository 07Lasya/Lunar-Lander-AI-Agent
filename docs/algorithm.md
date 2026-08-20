# Algorithm Details: PSO + Tabu Search

## Overview

This project trains a **linear softmax policy** for the `LunarLander-v2` environment using a hybrid of two metaheuristic algorithms:

| Algorithm | Role |
|---|---|
| **Particle Swarm Optimisation (PSO)** | Global exploration — swarm converges toward high-reward parameter regions |
| **Tabu Search** | Diversification — prevents premature convergence by banning recently visited best positions |

---

## Policy Architecture

```
Observation (8D) ──► Linear Layer (W: 8×4, b: 4) ──► Softmax ──► Action probabilities (4)
```

- **Input**: 8-dimensional observation vector from Gymnasium `[x, y, vx, vy, θ, ω, left_contact, right_contact]`
- **Parameters**: 36 floats (32 weights + 4 biases)
- **Output**: Discrete action ∈ {0=do nothing, 1=fire left, 2=fire main, 3=fire right}
- **Stability**: Numerically stable softmax via max-subtraction before exponentiation

---

## PSO Dynamics

Each particle `i` carries a **position** `x_i` (a length-36 parameter vector) and a **velocity** `v_i`.

At every iteration:

```
v_i ← w·v_i + c1·r1·(pbest_i − x_i) + c2·r2·(gbest − x_i)
x_i ← x_i + v_i
```

| Symbol | Meaning | Default |
|--------|---------|---------|
| `w` | Inertia weight | 0.5 |
| `c1` | Cognitive coefficient | 1.5 |
| `c2` | Social coefficient | 1.5 |
| `r1, r2` | Random uniform ∈ [0,1] | — |
| `pbest_i` | Particle's personal best position | — |
| `gbest` | Global best position | — |

---

## Tabu Search Integration

After each global-best update, the new position is compared against a **tabu list** of recent best positions:

- If the Euclidean distance to any tabu entry is < 0.1, the update is **rejected** (tabu)
- Otherwise, the position is accepted and added to the front of the tabu list
- The list is capped at `tabu_tenure` (default: 10) entries — oldest entries are evicted

This prevents the swarm from oscillating around a local optimum already visited recently.

---

## Fitness Function

For each candidate parameter vector, we run `n_eval_episodes` (default: 5) episodes and return the **mean total reward**. The gymnasium score for a successful landing is ≥ 200.

---

## Hyperparameter Recommendations

| Parameter | Recommended range |
|---|---|
| `n_particles` | 30–60 |
| `iterations` | 200–500 |
| `n_eval_episodes` | 5–10 |
| `tabu_tenure` | 5–15 |
| `w` | 0.4–0.7 |
| `c1`, `c2` | 1.2–2.0 |

---

## Results

Trained for **300 iterations** with **40 particles**, the optimised agent achieves:

- **Mean reward**: ~235 over 100 evaluation episodes  
- **Landing success rate**: ~87%
- **Training time**: ~45 minutes on CPU (no GPU required)
