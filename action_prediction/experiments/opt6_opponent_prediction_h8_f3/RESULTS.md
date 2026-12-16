# OPT6 - Multiplayer Opponent Prediction

## Objective

Adapt the action prediction framework to multiplayer
Battlesnake and investigate whether learned opponent
predictions improve a rule-based agent.

## Experimental configuration

- Opponent observations: 7008
- Valid prediction sequences: 6508
- Observation features: 30
- History length: 8
- Prediction horizon: 3
- Model architectures: 5
- Training seeds per architecture: 3
- Trained models: 15
- Evaluation runs: 18
- Selected model: Current-state MLP, seed 0
- Selected model parameters: 2764
- Risk tolerance: 0.10

## Offline prediction results

Current-state MLP averages across three training seeds:

- Action accuracy: 67.67%
- First-step accuracy: 79.70%
- Second-step accuracy: 65.77%
- Third-step accuracy: 57.53%
- Exact sequence accuracy: 39.35%
- Exact endpoint accuracy: 41.66%
- Average endpoint error: 1.68 cells

## Agent integration

The trained model was integrated into the existing
rule-based agent.

Predicted action probabilities were converted into
future head-position probabilities.

Weighted positional risks were used to filter movement
candidates after collision avoidance and flood-fill
space filtering.

The original competitive food search and BFS logic
were preserved.

Prediction failures restore the original rule-based
decision process.

## Integration testing

- Tested multiplayer observations: 100
- Prediction calls: 86
- Prediction errors: 0
- Reduced candidate sets: 2
- Changed movements: 1
- Movement change rate: 1%

## Timing results

- Original average decision time: 0.514 ms
- Warm enhanced average decision time: 1.283 ms
- Cold first decision: 396.272 ms
- First decision after warm-up: 2.147 ms
- Game timeout: 500 ms

## Competitive gameplay

Both configurations played 50 games against the
same rule-based opponent using seeds 3001-3050.

| Metric | Baseline | Prediction |
|---|---:|---:|
| Games | 50 | 50 |
| Wins | 27 | 24 |
| Losses | 23 | 25 |
| Draws | 0 | 1 |
| Win rate | 54% | 48% |
| Average game turns | 115.30 | 126.46 |
| Average agent points | 12.66 | 13.32 |
| Average opponent points | 13.10 | 14.58 |

## Paired statistical analysis

- Improved outcomes: 5
- Worsened outcomes: 7
- Unchanged outcomes: 38
- Win rate difference: -6 percentage points
- McNemar exact p-value: 0.548828
- Significance threshold: 0.05

No statistically significant difference in win rate
was observed.

## Limitations

- Only one opponent type was used for model training.
- The prediction horizon was limited to three actions.
- Risk tolerance was manually selected.
- Future positions were approximated without fully
  simulating both snakes' interactions.
- Windows TCP connection failures interrupted earlier
  baseline attempts.
- The baseline experiment was recovered using five
  batches of ten games.
- All five successful baseline logs passed the error
  verification check.
- No simulator log was retained for the prediction
  experiment, so movement request failures cannot
  be independently ruled out.
- Gameplay conclusions should therefore be considered
  provisional.

## Conclusion

The multiplayer opponent prediction framework was
successfully implemented, trained, evaluated and
integrated into the existing rule-based agent.

However, improved opponent prediction did not
translate into improved competitive win rate.

The results demonstrate that prediction accuracy and
decision-making performance are separate objectives.

More sophisticated tactical planning and risk-aware
decision-making could potentially improve the use
of learned opponent predictions.
