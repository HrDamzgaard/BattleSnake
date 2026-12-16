# Action prediction — completed experiment

History: 8 observations. Prediction: next 1 actions.
Inputs contain only observed state features. Targets start at the final observed turn.

## Phase results

0. Explored 80 supplied solo games (see plot below).
1. Created windows; retained only examples whose recorded future survives the whole horizon.
   - test: 12 games, 1,461 windows.
   - train: 56 games, 6,913 windows.
   - validation: 12 games, 1,378 windows.
2. Trained RNN: 5,124 parameters; seeds [0]; best validation epochs [24].
3. Trained LSTM: 19,716 parameters; seeds [0]; best validation epochs [25].
4. Evaluated on untouched test games and simulated the predicted action sequences.

| Model | Action accuracy ↑ | Exact sequence ↑ | Action NLL ↓ | Simulated survival ↑ | Correct endpoint ↑ |
|---|---:|---:|---:|---:|---:|
| LSTM | 76.6% | 76.6% | 0.577 | 99.5% | 76.6% |
| RNN | 77.2% | 77.2% | 0.582 | 99.8% | 77.2% |
| Uniform paths | 45.0% | 42.4% | 0.930 | 100.0% | 42.4% |

Metrics are averaged within each game, then over games and training seeds. Action accuracy uses each step's marginal argmax. Exact-sequence and rollout metrics use the displayed decoding rule: NN per-step argmax; one reproducibly sampled uniform complete path (every baseline path ties for highest joint probability).

The simple NN produces separate action distributions from one observed history. It does not condition later predictions on earlier predicted actions. Consequently, a predicted sequence can reverse into the body or hit a wall. Collisions are counted and shown, never repaired.

Simulation uses currently known food and does not invent future food spawns. Simulated survival is survival over the short forecast horizon, not whole-game playing strength. Recorded examples are conditioned on survival; these results do not measure prediction near death.

The source agent implementation is not provided. Neither a benefit from long memory nor LSTM superiority is guaranteed. Compare history lengths or a current-state-only model to investigate this.

## Figures

![Recorded games](step_0_recordings.png)

![RNN learning](rnn_learning.png)

![LSTM learning](lstm_learning.png)

Figures use training seed 0; middle windows from the four lowest-seed test games, selected without looking at accuracy. Endpoint heatmaps come from 200 simulated samples per model and use the same 0–1 scale. Sampled death mass is shown separately; sampled heatmaps are estimates.

![Example 1](example_1.png)

![Action rollout 1](example_1.gif)

![Example 2](example_2.png)

![Action rollout 2](example_2.gif)

![Example 3](example_3.png)

![Action rollout 3](example_3.gif)

![Example 4](example_4.png)

![Action rollout 4](example_4.gif)
