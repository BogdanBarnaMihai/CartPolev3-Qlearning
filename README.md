# Q-Learning Agent for CartPole-v1

Tabular Q-Learning implementation from scratch using Python, NumPy, and Gymnasium to solve the CartPole-v1 control problem.

## Result
Mean sum of rewards: **315** across 3,500 training episodes
(random agent baseline: ~50 | theoretical maximum: 500)

## How it works

CartPole has a continuous state space — cart position, cart velocity, pole angle, and angular velocity. Since a Q-table requires discrete indices, each dimension is discretized into 30 bins using `np.linspace` and `np.digitize`, producing a **30×30×30×30×2 Q-matrix** (~1.6M learnable values).

The agent learns via the Temporal Difference update:

Q(s,a) ← Q(s,a) + α · (r + γ · maxQ(s') − Q(s,a))

## Implementation details

- **Exploration**: fully random for first 500 episodes, epsilon-greedy afterwards, decay starts after episode 2,500
- **Reward shaping**: bonus +0.5 for pole angle < 0.1 rad, +0.1 for < 0.175 rad, penalties for larger angles
- **Bounds clipping**: CartPole velocities are theoretically infinite — manually clipped to [-3, 3] and [-10, 10]
- **Q-matrix init**: `np.random.uniform(0, 1)` — optimistic initialization to encourage early exploration

## Parameters

| Parameter | Value |
|-----------|-------|
| Alpha (learning rate) | 0.1 |
| Gamma (discount factor) | 1.0 |
| Epsilon (initial) | 0.2 |
| Episodes | 3,500 |
| Bins per dimension | 30 |

## Stack
- Python 3.12
- NumPy
- Gymnasium
