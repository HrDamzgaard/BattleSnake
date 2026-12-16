# Exercise 5 - Tabular Q-Learning

## Objective

Train a Battlesnake agent through reinforcement learning
without imitation learning or a teacher agent.

## Experiments

- Seven experimental configurations
- Three training seeds per configuration
- 21 comparative training runs
- 126000 comparative training episodes
- 2800 development evaluation records
- 400 final evaluation records

## Development results

| Configuration | Return | Apples | Steps |
|---|---:|---:|---:|
| Baseline | 12.90 | 14.59 | 84.64 |
| No movement penalty | 13.80 | 14.80 | 89.01 |
| Alpha 0.01 | 13.46 | 15.19 | 89.16 |
| Alpha 0.5 | 11.95 | 13.84 | 103.45 |
| Gamma zero | 7.86 | 9.69 | 93.79 |
| Health features | 12.90 | 14.59 | 84.64 |
| Project features | 13.08 | 14.84 | 91.71 |

## Selected configuration

- Alpha: 0.01
- Gamma: 0.95
- Episodes: 6000
- Training seeds: 0, 1, 2
- State representation: original six features
- Possible states: 144
- Q-values: 576

Selected based on mean apple collection.

## Final held-out results

- Mean return: 13.1132
- Return standard deviation: 0.4188
- Mean apples: 14.8167
- Apples standard deviation: 0.4474
- Mean steps: 86.4933
- Steps standard deviation: 3.4721
- Time-limit fraction: 0.0033

The random agent collected approximately 0.06 apples
and survived approximately 4.2 steps on average.

## Conclusions

Q-learning substantially outperformed random action
selection.

Lower alpha produced consistent results across seeds.
Higher alpha improved survival but collected less food.

Removing the movement penalty slightly improved food
collection and survival.

Gamma zero reduced food collection, illustrating the
importance of considering future rewards.

Adding health produced identical baseline results.
Adding distance and reachable-space features modestly
improved performance but increased the Q-table size
and computational cost.

## Limitations

- Compact state encoding causes state aliasing.
- Only three independent training seeds per configuration.
- No formal statistical significance tests.
- Exploration decay schedules were not compared separately.
- Raw returns across reward configurations are not directly
  comparable.
- Reachable space uses an approximate static-body model.
- Official Battlesnake engine demonstration is unconfirmed.
- Time-limit truncation does not represent a win.
