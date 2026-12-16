# Exercises 6 and 7 - DQN, PPO and MCTS

## Training

- DQN: 2 seeds, 20000 steps each
- PPO: 2 seeds, 20000 steps each
- Total training interactions: 80000
- Four trained neural network models
- MCTS requires no preliminary training

## Deep reinforcement learning evaluation

700 evaluation games across 100 environment seeds.

| Policy | Return | Apples | Turns |
|---|---:|---:|---:|
| DQN greedy | 12.74 | 14.50 | 91.53 |
| PPO greedy | 8.30 | 9.99 | 79.92 |
| PPO stochastic | 9.33 | 10.94 | 72.92 |
| Random | -0.85 | 0.17 | 3.52 |

## Final matched comparison

20 shared environment seeds, 180 evaluation records.
140 reused deep RL records and 40 new MCTS records.

| Policy | Return | Apples | Turns |
|---|---:|---:|---:|
| MCTS 64 | 19.09 | 21.25 | 138.30 |
| MCTS 16 | 12.55 | 14.60 | 120.25 |
| DQN greedy | 11.83 | 13.53 | 83.97 |
| PPO stochastic | 9.36 | 10.95 | 70.75 |
| PPO greedy | 8.69 | 10.40 | 82.75 |
| Random | -0.97 | 0.05 | 2.95 |

## MCTS decision latency

| Iterations | Mean ms | Maximum ms |
|---|---:|---:|
| 16 | 3.319 | 8.533 |
| 64 | 10.948 | 36.167 |

## Conclusions

PPO achieved better exploratory training performance,
but DQN achieved better evaluation performance.

Stochastic PPO improved food collection compared
with deterministic PPO.

MCTS 64 achieved the best matched evaluation results.

Increasing MCTS iterations from 16 to 64 improved
food collection by approximately 45.5 percent,
but increased mean decision time by approximately
3.3 times.

Single-game replay results were not representative
of the overall MCTS performance.

## Limitations

- Only two independent training seeds per RL algorithm.
- No formal statistical significance tests.
- Hyperparameters were not extensively optimized.
- MCTS uses a limited 12-move search horizon.
- The evaluation uses solo Battlesnake.
- Latency excludes HTTP and external engine overhead.
- Final matched comparison reuses earlier RL results.
- Official engine demonstrations remain unconfirmed.
- Corrected MCTS board-preservation test is unconfirmed.
