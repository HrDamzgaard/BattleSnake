# Action prediction — completed experiment

History: 8 observations. Prediction: next 3 actions.
Observation features: 14.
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
OPT5B. Trained AUTOREGRESSIVE_RNN: 9,924 parameters; seeds [0, 1, 2]; best validation epochs [25, 24, 25].
4. Evaluated on held-out test games and simulated the predicted action sequences.
OPT5A. Compared independent and constrained decoding using identical trained models.
OPT5B. Evaluated autoregressive prediction using greedy self-feeding.

| Model | Marginal accuracy ↑ | Decoded accuracy ↑ | Exact sequence ↑ | Action NLL ↓ | Simulated survival ↑ | Correct endpoint ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Autoregressive RNN | 65.1% | 65.1% | 29.8% | 0.820 | 87.0% | 33.9% |
| Current-state MLP | 65.0% | 65.0% | 29.9% | 0.833 | 85.9% | 33.4% |
| Current-state MLP (constrained) | 65.0% | 67.4% | 35.5% | 0.833 | 100.0% | 40.8% |
| Flattened MLP | 64.8% | 64.8% | 29.7% | 0.850 | 87.2% | 33.4% |
| Flattened MLP (constrained) | 64.8% | 66.6% | 34.1% | 0.850 | 100.0% | 39.7% |
| LSTM | 63.8% | 63.8% | 28.6% | 0.840 | 86.6% | 32.4% |
| LSTM (constrained) | 63.8% | 66.3% | 33.5% | 0.840 | 100.0% | 39.2% |
| RNN | 64.4% | 64.4% | 29.1% | 0.833 | 86.3% | 32.9% |
| RNN (constrained) | 64.4% | 67.0% | 34.4% | 0.833 | 100.0% | 40.1% |
| Uniform paths | 48.6% | 37.0% | 7.9% | 1.056 | 100.0% | 14.7% |

Metrics are averaged within each game, then over games and training seeds. Marginal accuracy and action NLL use the original probability distributions. Decoded accuracy, exact sequence accuracy, survival and endpoint accuracy use the selected action sequence.

Original neural decoding selects independent per-step argmax actions. Constrained decoding selects the highest-probability complete surviving path. If no surviving path exists, the decoder falls back to the highest-probability available sequence.

The uniform-path baseline selects one reproducibly sampled complete path.

The original neural architectures produce separate action distributions from one observed history. They do not condition later predictions on earlier predicted actions. Constrained decoding changes the selected sequence without changing the model weights.

The autoregressive RNN predicts actions sequentially and feeds each predicted action into the next decoder step. It uses greedy self-feeding during training and evaluation. The independent constrained decoder is not applied to the autoregressive architecture.

For the autoregressive RNN, marginal accuracy refers to per-step greedy prediction accuracy. Action NLL measures recorded-action loss along the greedy predicted prefix, not the exact likelihood of the recorded action sequence.

Simulation uses currently known food and does not invent future food spawns. Simulated survival is survival over the short forecast horizon, not whole-game playing strength. Recorded examples are conditioned on survival; these results do not measure prediction near death.

The source agent implementation is not provided. Neither a benefit from long memory nor LSTM superiority is guaranteed. Compare history lengths or a current-state-only model to investigate this.

## Figures

The supplied example figures display the original unconstrained neural decoding methods.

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
