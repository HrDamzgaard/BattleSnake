# Action prediction — completed experiment

History: 8 observations. Prediction: next 3 actions.
Inputs contain only observed state features. Targets start at the final observed turn.

## Phase results

0. Explored 80 supplied solo games (see plot below).
1. Created windows; retained only examples whose recorded future survives the whole horizon.
   - test: 12 games, 1,437 windows.
   - train: 56 games, 6,801 windows.
   - validation: 12 games, 1,354 windows.
2. Trained RNN: 5,900 parameters; seeds [0, 1, 2]; best validation epochs [25, 25, 25].
3. Trained LSTM: 21,260 parameters; seeds [0, 1, 2]; best validation epochs [25, 24, 25].
OPT2A. Trained MLP: 8,012 parameters; seeds [0, 1, 2]; best validation epochs [25, 24, 25].
OPT2B. Trained CURRENT_MLP: 1,740 parameters; seeds [0, 1, 2]; best validation epochs [23, 25, 25].
4. Evaluated on untouched test games and simulated the predicted action sequences.

| Model | Action accuracy ↑ | Exact sequence ↑ | Action NLL ↓ | Simulated survival ↑ | Correct endpoint ↑ |
|---|---:|---:|---:|---:|---:|
| Current-state MLP | 65.0% | 29.9% | 0.833 | 85.9% | 33.4% |
| Flattened MLP | 64.8% | 29.7% | 0.850 | 87.2% | 33.4% |
| LSTM | 63.8% | 28.6% | 0.840 | 86.6% | 32.4% |
| RNN | 64.4% | 29.1% | 0.833 | 86.3% | 32.9% |
| Uniform paths | 48.6% | 7.9% | 1.056 | 100.0% | 14.7% |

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
