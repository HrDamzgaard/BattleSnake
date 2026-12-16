"""Supplied evaluation: action probabilities, simulated paths and uncertainty."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import settings as cfg
from supplied_pipeline import load_data, read_recording
from supplied_simulation import uniform_paths, simulate, constrained_decode


def scores(probabilities, chosen, targets, row, actual_future):
    p = probabilities[np.arange(cfg.FUTURE), targets]

    rollout = simulate(row, chosen)

    return dict(
        action_accuracy=float(
            (probabilities.argmax(-1) == targets).mean()
        ),

        # OPT5A [DONE]: Measure accuracy after decoding.
        decoded_action_accuracy=float(
            (np.asarray(chosen) == targets).mean()
        ),

        sequence_accuracy=float(
            np.array_equal(chosen, targets)
        ),

        action_nll=float(
            -np.log(p.clip(1e-7, 1)).mean()
        ),

        rollout_survival=float(
            rollout[-1]['alive']
        ),

        endpoint_accuracy=float(
            rollout[-1]['alive'] and
            tuple(rollout[-1]['body'][0]) ==
            tuple(actual_future[-1]['body'][0])
        )
    )


def predict(kind, model_class, seed, observations, metadata):
    if not (cfg.MODELS/f'{kind}_seed_{seed}.pt').is_file():
        raise FileNotFoundError(f'Train your {kind.upper()} with seed {seed} in Step 2/3 before running the comparison.')
    checkpoint = torch.load(cfg.MODELS/f'{kind}_seed_{seed}.pt', map_location='cpu', weights_only=True)
    if checkpoint['metadata'] != metadata or checkpoint['kind'] != kind:
        raise ValueError('Checkpoint does not match this dataset. Retrain both models.')
    model = model_class(len(cfg.FEATURES), checkpoint['hidden'], cfg.FUTURE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(batch)).softmax(-1).numpy()
                               for batch in np.array_split(observations, max(1, len(observations)//256))])


def main():
    from step_2_actions_train_rnn import (ActionRNN, ActionMLP, CurrentMLP, ActionAutoregressiveRNN)
    from step_3_actions_train_lstm import ActionLSTM
    from supplied_visualization import examples
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = parser.parse_args()
    torch.set_num_threads(2)
    data, metadata = load_data()
    df = read_recording()
    indices = np.flatnonzero(data['split'] == 'test')
    rows = [df.loc[data['row_index'][i]].to_dict() for i in indices]
    # Explicit turn lookup; never assume that another game's row is the future.
    lookup = {(r['game_id'], r['turn']): r for r in df.to_dict('records')}
    actual = [[lookup[(r['game_id'], r['turn']+h)] for h in range(1, cfg.FUTURE+1)] for r in rows]
    rng = np.random.default_rng(42)
    baseline, paths, chosen, fallback_count = [], [], [], 0
    for row in rows:
        sequences, probabilities, fallback = uniform_paths(row, cfg.FUTURE)
        baseline.append(probabilities)
        paths.append(sequences)
        chosen.append(sequences[rng.integers(len(sequences))])
        fallback_count += fallback
    predictions = {'Uniform paths': np.array(baseline)}
    choices = {'Uniform paths': np.array(chosen)}
    runs = [('Uniform paths', -1, predictions['Uniform paths'], choices['Uniform paths'])]
    
    # OPT2 [DONE]: Register all four neural architectures.
    model_specs = [
        ('RNN', 'rnn', ActionRNN),
        ('LSTM', 'lstm', ActionLSTM),
        ('Flattened MLP', 'mlp', ActionMLP),
        ('Current-state MLP', 'current_mlp', CurrentMLP),
        ('Autoregressive RNN', 'autoregressive_rnn', ActionAutoregressiveRNN)
    ]
    
    constrained_fallback_count = 0

    for seed in args.seeds:
        for name, kind, cls in model_specs:

            probabilities = predict(
                kind,
                cls,
                seed,
                data['observations'][indices],
                metadata
            )

            actions = probabilities.argmax(-1)

            runs.append(
                (name, seed, probabilities, actions)
            )

            if kind == 'autoregressive_rnn':
                continue

            constrained_actions = []

            for row, probs in zip(rows, probabilities):

                decoded, fallback = constrained_decode(
                    row, probs
                )

                constrained_actions.append(decoded)
                constrained_fallback_count += int(fallback)

            constrained_actions = np.asarray(
                constrained_actions,
                dtype=np.int64
            )

            constrained_name = f'{name} (constrained)'

            runs.append(
                (
                    constrained_name,
                    seed,
                    probabilities,
                    constrained_actions
                )
            )

            # Preserve the original supplied visualizations.
            if seed == args.seeds[0]:
                predictions[name] = probabilities
                choices[name] = actions

    print(
        'Constrained decoding fallbacks:',
        constrained_fallback_count
    )
    
    records = []
    for name, seed, probabilities, actions in runs:
        for j, index in enumerate(indices):
            records.append(dict(model=name, training_seed=seed, game_seed=int(data['seed'][index]),
                turn=int(data['turn'][index]), **scores(probabilities[j], actions[j],
                    data['actions'][index], rows[j], actual[j])))
    table = pd.DataFrame(records)
    # OPT5A [DONE]: Include decoded-action accuracy.
    metrics = [
        'action_accuracy',
        'decoded_action_accuracy',
        'sequence_accuracy',
        'action_nll',
        'rollout_survival',
        'endpoint_accuracy'
    ]
    by_game = table.groupby(['model', 'training_seed', 'game_seed'])[metrics].mean()
    by_run = by_game.groupby(['model', 'training_seed']).mean()
    summary = by_run.groupby('model').mean()
    cfg.RESULTS.mkdir(exist_ok=True)
    by_game.to_csv(cfg.RESULTS/'test_by_game.csv')
    by_run.to_csv(cfg.RESULTS/'test_by_run.csv')
    summary.to_csv(cfg.RESULTS/'test_summary.csv')
    table.to_csv(cfg.RESULTS/'test_examples.csv', index=False)
    manifest = dict(metadata=metadata, training_seeds=args.seeds, visualization_training_seed=args.seeds[0],
                    test_windows=len(indices), test_games=len(np.unique(data['seed'][indices])),
                    baseline_fallbacks=fallback_count, baseline_random_seed=42)
    (cfg.RESULTS/'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2))
    examples(data, indices, rows, actual, predictions, choices, paths, df, args.seeds[0])
    report(summary, manifest)
    print(summary.to_string(float_format=lambda x: f'{x:.4f}'))
    print(f'{len(indices)} test windows; {manifest["test_games"]} held-out games; {fallback_count} baseline fallbacks.')


def report(summary, manifest):
    splits = pd.read_csv(cfg.DATA/'split_summary.csv')

    lines = [
        '# Action prediction — completed experiment',
        '',
        f'History: {cfg.HISTORY} observations. Prediction: next {cfg.FUTURE} actions.',
        f'Observation features: {len(cfg.FEATURES)}.',
        'Inputs contain only observed state features. Targets start at the final observed turn.',
        '',
        '## Phase results',
        '',
        f'0. Explored {read_recording().game_id.nunique()} supplied solo games (see plot below).',
        '1. Created windows; retained only examples whose recorded future survives the whole horizon.'
    ]

    for row in splits.itertuples():
        lines.append(
            f'   - {row.split}: {row.games} games, '
            f'{row.windows:,} windows.'
        )

    for number, name in [
        (2, 'rnn'),
        (3, 'lstm'),
        ('OPT2A', 'mlp'),
        ('OPT2B', 'current_mlp'),
        ('OPT5B', 'autoregressive_rnn')
    ]:
        train = pd.read_csv(
            cfg.RESULTS/f'{name}_training.csv'
        )

        lines.append(
            f'{number}. Trained {name.upper()}: '
            f'{int(train.parameters.iloc[0]):,} parameters; '
            f'seeds {train.seed.tolist()}; '
            f'best validation epochs {train.best_epoch.tolist()}.'
        )

    lines += [
        '4. Evaluated on held-out test games and simulated the predicted action sequences.',
        'OPT5A. Compared independent and constrained decoding using identical trained models.',
        'OPT5B. Evaluated autoregressive prediction using greedy self-feeding.',
        '',
        '| Model | Marginal accuracy ↑ | Decoded accuracy ↑ | Exact sequence ↑ | Action NLL ↓ | Simulated survival ↑ | Correct endpoint ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|'
    ]

    for name, r in summary.iterrows():
        lines.append(
            f'| {name} | '
            f'{r.action_accuracy:.1%} | '
            f'{r.decoded_action_accuracy:.1%} | '
            f'{r.sequence_accuracy:.1%} | '
            f'{r.action_nll:.3f} | '
            f'{r.rollout_survival:.1%} | '
            f'{r.endpoint_accuracy:.1%} |'
        )

    lines += [
        '',
        'Metrics are averaged within each game, then over '
        'games and training seeds. Marginal accuracy and '
        'action NLL use the original probability distributions. '
        'Decoded accuracy, exact sequence accuracy, survival '
        'and endpoint accuracy use the selected action sequence.',
        '',

        'Original neural decoding selects independent per-step '
        'argmax actions. Constrained decoding selects the '
        'highest-probability complete surviving path. '
        'If no surviving path exists, the decoder falls back '
        'to the highest-probability available sequence.',
        '',

        'The uniform-path baseline selects one reproducibly '
        'sampled complete path.',
        '',

        'The original neural architectures produce separate action '
        'distributions from one observed history. '
        'They do not condition later predictions on earlier '
        'predicted actions. Constrained decoding changes '
        'the selected sequence without changing the model weights.',
        '',

        'The autoregressive RNN predicts actions sequentially '
        'and feeds each predicted action into the next decoder step. '
        'It uses greedy self-feeding during training and evaluation. '
        'The independent constrained decoder is not applied '
        'to the autoregressive architecture.',
        '',

        'For the autoregressive RNN, marginal accuracy refers '
        'to per-step greedy prediction accuracy. '
        'Action NLL measures recorded-action loss along the '
        'greedy predicted prefix, not the exact likelihood '
        'of the recorded action sequence.',
        '',

        'Simulation uses currently known food and does not '
        'invent future food spawns. Simulated survival is '
        'survival over the short forecast horizon, not '
        'whole-game playing strength. Recorded examples '
        'are conditioned on survival; these results do not '
        'measure prediction near death.',
        '',

        'The source agent implementation is not provided. '
        'Neither a benefit from long memory nor LSTM '
        'superiority is guaranteed. Compare history lengths '
        'or a current-state-only model to investigate this.',
        '',

        '## Figures',
        '',
        'The supplied example figures display the original '
        'unconstrained neural decoding methods.',
        '',

        '![Recorded games](step_0_recordings.png)',
        '',
        '![RNN learning](rnn_learning.png)',
        '',
        '![LSTM learning](lstm_learning.png)',
        '',

        f'Figures use training seed {manifest["visualization_training_seed"]}; '
        'middle windows from the four lowest-seed test games, '
        'selected without looking at accuracy. Endpoint heatmaps '
        'come from 200 simulated samples per model and use the '
        'same 0–1 scale. Sampled death mass is shown separately; '
        'sampled heatmaps are estimates.',
        ''
    ]

    for number in range(1, 5):
        lines += [
            f'![Example {number}](example_{number}.png)',
            '',
            f'![Action rollout {number}](example_{number}.gif)',
            ''
        ]

    (cfg.RESULTS/'RESULTS.md').write_text(
        '\n'.join(lines),
        encoding='utf8'
    )

def evaluate_opponents(seeds=(0, 1, 2)):

    import gzip
    import json
    import numpy as np
    import pandas as pd
    import torch

    from supplied_pipeline import load_data

    from step_2_actions_train_rnn import (
        ActionRNN,
        ActionMLP,
        CurrentMLP,
        ActionAutoregressiveRNN
    )

    from step_3_actions_train_lstm import ActionLSTM

    torch.set_num_threads(2)

    data, metadata = load_data(opponent=True)

    cfg.OPPONENT_RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    train_mask = data['split'] == 'train'
    test_mask = data['split'] == 'test'

    observations = data['observations'][test_mask]
    targets = data['actions'][test_mask]

    game_seeds = data['seed'][test_mask]
    turns = data['turn'][test_mask]

    row_indices = data['row_index'][test_mask]

    with gzip.open(
        cfg.OPPONENT_RECORDING,
        'rt',
        encoding='utf-8'
    ) as f:
        rows = json.load(f)

    test_rows = [
        rows[int(index)]
        for index in row_indices
    ]

    lookup = {
        (
            row['game_id'],
            row['opponent_id'],
            row['turn']
        ): row
        for row in rows
    }

    deltas = np.asarray(
        cfg.DELTAS,
        dtype=np.int64
    )

    heads = np.asarray([
        row['body'][0]
        for row in test_rows
    ])

    actual_endpoints = np.asarray([
        lookup[(
            row['game_id'],
            row['opponent_id'],
            row['turn'] + cfg.FUTURE
        )]['body'][0]
        for row in test_rows
    ])

    # Confirm that reconstructed targets match
    # the actual recorded endpoint.
    reconstructed_endpoints = (
        heads + deltas[targets].sum(axis=1)
    )

    assert np.array_equal(
        reconstructed_endpoints,
        actual_endpoints
    )

    records = []

    # Shared scoring function for all models.
    def record_scores(
        name, seed, probabilities, chosen
    ):

        correct = chosen == targets

        predicted_endpoints = (
            heads + deltas[chosen].sum(axis=1)
        )

        endpoint_distances = np.abs(
            predicted_endpoints - actual_endpoints
        ).sum(axis=1)

        target_probabilities = np.take_along_axis(
            probabilities,
            targets[..., None],
            axis=-1
        ).squeeze(-1)

        losses = -np.log(
            target_probabilities.clip(1e-7, 1.0)
        )

        for i in range(len(targets)):

            records.append({
                'model': name,
                'training_seed': seed,
                'game_seed': int(game_seeds[i]),
                'turn': int(turns[i]),

                'action_accuracy':
                    float(correct[i].mean()),

                'step_1_accuracy':
                    float(correct[i, 0]),

                'step_2_accuracy':
                    float(correct[i, 1]),

                'step_3_accuracy':
                    float(correct[i, 2]),

                'sequence_accuracy':
                    float(correct[i].all()),

                'action_nll':
                    float(losses[i].mean()),

                'endpoint_accuracy':
                    float(endpoint_distances[i] == 0),

                'endpoint_distance':
                    float(endpoint_distances[i])
            })

    # -------------------------------------------------
    # Baseline 1: Uniform random actions.
    # -------------------------------------------------

    rng = np.random.default_rng(42)

    uniform_probabilities = np.full(
        (len(targets), cfg.FUTURE, 4),
        0.25,
        dtype=np.float32
    )

    uniform_actions = rng.integers(
        0,
        4,
        size=targets.shape
    )

    record_scores(
        'Uniform random',
        -1,
        uniform_probabilities,
        uniform_actions
    )

    # -------------------------------------------------
    # Baseline 2: Training action frequencies.
    # -------------------------------------------------

    counts = np.bincount(
        data['actions'][train_mask].flatten(),
        minlength=4
    )

    frequencies = counts / counts.sum()

    frequency_probabilities = np.broadcast_to(
        frequencies,
        uniform_probabilities.shape
    ).copy()

    frequency_actions = (
        frequency_probabilities.argmax(axis=-1)
    )

    record_scores(
        'Action frequency',
        -1,
        frequency_probabilities,
        frequency_actions
    )

    print('Training action frequencies:')

    for action, probability in zip(
        cfg.ACTIONS, frequencies
    ):
        print(action, round(float(probability), 6))

    # -------------------------------------------------
    # Baseline 3: Repeat the last observed movement.
    # -------------------------------------------------

    previous_actions = []

    for row in test_rows:

        previous = lookup[(
            row['game_id'],
            row['opponent_id'],
            row['turn'] - 1
        )]

        dx = (
            row['body'][0][0]
            - previous['body'][0][0]
        )

        dy = (
            row['body'][0][1]
            - previous['body'][0][1]
        )

        previous_action = list(
            cfg.DELTAS
        ).index((dx, dy))

        previous_actions.append(previous_action)

    repeat_actions = np.repeat(
        np.asarray(previous_actions)[:, None],
        cfg.FUTURE,
        axis=1
    )

    # Deterministic probability distribution.
    repeat_probabilities = np.eye(
        4,
        dtype=np.float32
    )[repeat_actions]

    record_scores(
        'Repeat last action',
        -1,
        repeat_probabilities,
        repeat_actions
    )

    # -------------------------------------------------
    # Neural architectures.
    # -------------------------------------------------

    model_specs = [
        ('RNN', 'rnn', ActionRNN),

        ('LSTM', 'lstm', ActionLSTM),

        ('Flattened MLP', 'mlp', ActionMLP),

        ('Current-state MLP',
         'current_mlp', CurrentMLP),

        ('Autoregressive RNN',
         'autoregressive_rnn',
         ActionAutoregressiveRNN)
    ]

    for name, kind, model_class in model_specs:

        for seed in seeds:

            checkpoint_path = (
                cfg.OPPONENT_MODELS
                / f'{kind}_seed_{seed}.pt'
            )

            checkpoint = torch.load(
                checkpoint_path,
                map_location='cpu',
                weights_only=True
            )

            if checkpoint['metadata'] != metadata:
                raise ValueError(
                    f'Incompatible checkpoint: {checkpoint_path}'
                )

            if checkpoint['kind'] != kind:
                raise ValueError(
                    'Incorrect checkpoint architecture.'
                )

            model = model_class(
                len(cfg.OPPONENT_FEATURES),
                checkpoint['hidden'],
                cfg.FUTURE
            )

            model.load_state_dict(
                checkpoint['state_dict']
            )

            model.eval()

            batches = []

            with torch.no_grad():

                for start in range(
                    0,
                    len(observations),
                    cfg.BATCH_SIZE
                ):

                    batch = observations[
                        start:start + cfg.BATCH_SIZE
                    ]

                    logits = model(
                        torch.from_numpy(batch)
                    )

                    probabilities = (
                        logits.softmax(dim=-1).numpy()
                    )

                    batches.append(probabilities)

            probabilities = np.concatenate(
                batches,
                axis=0
            )

            chosen = probabilities.argmax(axis=-1)

            record_scores(
                name,
                seed,
                probabilities,
                chosen
            )

            print(
                f'Evaluated {name}, seed {seed}'
            )

    # -------------------------------------------------
    # Aggregate results by game, run and architecture.
    # -------------------------------------------------

    table = pd.DataFrame(records)

    metrics = [
        'action_accuracy',
        'step_1_accuracy',
        'step_2_accuracy',
        'step_3_accuracy',
        'sequence_accuracy',
        'action_nll',
        'endpoint_accuracy',
        'endpoint_distance'
    ]

    by_game = table.groupby([
        'model',
        'training_seed',
        'game_seed'
    ])[metrics].mean()

    by_run = by_game.groupby([
        'model',
        'training_seed'
    ])[metrics].mean()

    summary = by_run.groupby(
        'model'
    )[metrics].mean()

    table.to_csv(
        cfg.OPPONENT_RESULTS / 'test_examples.csv',
        index=False
    )

    by_game.to_csv(
        cfg.OPPONENT_RESULTS / 'test_by_game.csv'
    )

    by_run.to_csv(
        cfg.OPPONENT_RESULTS / 'test_by_run.csv'
    )

    summary.to_csv(
        cfg.OPPONENT_RESULTS / 'test_summary.csv'
    )

    manifest = {
        'metadata': metadata,
        'training_seeds': list(seeds),
        'test_windows': len(targets),
        'test_games': int(len(set(game_seeds))),
        'evaluation_runs': len(by_run),
        'baseline_random_seed': 42,
        'training_action_frequencies':
            frequencies.tolist(),
        'simulation_used': False
    }

    (
        cfg.OPPONENT_RESULTS
        / 'evaluation_manifest.json'
    ).write_text(
        json.dumps(manifest, indent=2)
    )

    print('\nOPPONENT PREDICTION RESULTS')
    print(summary.round(4).to_string())

    print('\nTest windows:', len(targets))
    print('Test games:', len(set(game_seeds)))
    print('Evaluation runs:', len(by_run))
    print('Evaluated examples:', len(table))

    print('\nOPPONENT EVALUATION COMPLETED')

    return summary

if __name__ == '__main__':
    main()
