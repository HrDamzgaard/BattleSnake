# Your evaluation

100 held-out environment seeds per policy; epsilon=0; no updates.
The same reset seeds are used for every policy; later food layouts can diverge when actions differ.

| Policy | Training seed | Mean return | Mean apples | Mean steps | At time limit |
|---|---:|---:|---:|---:|---:|
| Q-learning | 0 | 8.11 | 9.95 | 95.3 | 0.0% |
| Q-learning | 1 | 7.75 | 9.57 | 93.0 | 0.0% |
| Q-learning | 2 | 7.71 | 9.54 | 93.1 | 0.0% |
| Random | -1 | -1.01 | 0.03 | 4.7 | 0.0% |

Training curves include exploration; evaluation results do not. Survival is capped at 250 turns. A time limit is not a win or a death. The compact state merges different board situations, so optimal-policy guarantees for a full finite MDP do not apply directly.

![Training curves](training_curves.png)

![Training progression](training_seed_0.gif)

![Held-out game 1](evaluation_game_1.gif)

![Held-out game 2](evaluation_game_2.gif)

![Held-out game 3](evaluation_game_3.gif)
