"""Instructor-provided data preparation, training and plotting infrastructure."""
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import settings as cfg

from supplied_simulation import advance
from collections import deque

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_recording():
    return pd.read_json(cfg.RECORDING, orient='table')

def reachable_space(state):
    if not state ['alive']:
        return 0.0
    
    width = state['width']
    height = state['height']
    
    head = tuple(state['body'][0])
    
    occupied = {tuple(position) for position in state['body'][1:]}
    
    visited = {head}
    queue = deque([head])
    
    while queue:
        x, y = queue.popleft()
        
        for dx, dy in cfg.DELTAS:
            nx = x + dx
            ny = y + dy
            
            neighbour = (nx, ny)
            
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            
            if neighbour in occupied or neighbour in visited:
                continue
            
            visited.add(neighbour)
            queue.append(neighbour)
            
    return len(visited) / (width * height)

def encode_observation(row):
    """Fourteen current-state features; recorded/future actions are never inputs."""

    x, y = row['body'][0]
    w, h = row['width'], row['height']

    food = min(
        row['food'],
        key=lambda p: (
            abs(p[0] - x) + abs(p[1] - y),
            p[0],
            p[1]
        )
    ) if row['food'] else (x, y)

    next_states = [
        advance(row, action)
        for action in range(len(cfg.ACTIONS))
    ]

    safe = [
        float(state['alive'])
        for state in next_states
    ]

    space = [
        reachable_space(state)
        for state in next_states
    ]

    return np.array([
        x / (w - 1),
        y / (h - 1),
        (food[0] - x) / (w - 1),
        (food[1] - y) / (h - 1),
        row['health'] / 100,
        row['length'] / (w * h),

        *safe,
        *space

    ], dtype=np.float32)


def explore():
    df = read_recording()
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    row = df[df.alive].iloc[0]
    game = df[(df.game_id == row.game_id) & df.alive].sort_values('turn')
    xy = np.array([b[0] for b in game.body])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    axes[0].plot(xy[:, 0], xy[:, 1], color='#315ab0', alpha=.5)
    dots = axes[0].scatter(xy[:, 0], xy[:, 1], c=game.turn, cmap='viridis', s=15)
    axes[0].scatter(*xy[0], marker='o', s=95, facecolors='none', edgecolors='#111827', label='Start')
    axes[0].scatter(*xy[-1], marker='x', s=65, color='#c73f3f', label='Last living head')
    axes[0].legend(fontsize=8, loc='best')
    axes[0].set(xlim=(-.5, row.width-.5), ylim=(-.5, row.height-.5),
                title=f'Recorded head trajectory · game {row.seed}', xlabel='x', ylabel='y', aspect='equal')
    fig.colorbar(dots, ax=axes[0], label='Turn')
    counts = df.direction.value_counts().reindex(cfg.ACTIONS, fill_value=0)
    axes[1].bar(counts.index, counts, color='#315ab0')
    axes[1].set(title=f'Action counts across all {df.game_id.nunique()} games', ylabel='Count')
    fig.savefig(cfg.RESULTS/'step_0_recordings.png', dpi=150)
    plt.close(fig)
    print(f'{df.game_id.nunique()} games; {len(df):,} states; {len(cfg.FEATURES)} supplied features.')
    print('Features:', cfg.FEATURES)
    print('Example observation:', encode_observation(row))
    print('Next action:', row.direction)
    print('\nLeft: one game; color is time (purple = early, yellow = late). Lines join successive heads.')
    print('The line is the traveled path, not the body at a single turn. Revisited cells overlap.')
    print('Right: counts of the four actions across the complete dataset.')
    transitions = []
    records = game.head(9).to_dict('records')
    for current, following in zip(records, records[1:]):
        transitions.append(dict(turn=current['turn'], head=tuple(current['body'][0]),
            action=current['direction'], next_turn=following['turn'], next_head=tuple(following['body'][0])))
    preview = pd.DataFrame(transitions)
    preview.to_csv(cfg.RESULTS/'step_0_transitions.csv', index=False)
    print('\nFirst transitions of the displayed game (x right, y up):')
    print(preview.to_string(index=False))
    print('\nOpen results/step_0_recordings.png to inspect the figure.')


def prepare(make_example):
    df = read_recording()
    seeds = np.array(sorted(df.seed.unique()))
    if len(seeds) < 10:
        raise ValueError('Use at least 10 recorded games.')
    np.random.default_rng(cfg.SPLIT_SEED).shuffle(seeds)
    a, b = int(.7*len(seeds)), int(.85*len(seeds))
    splits = {int(s): name for name, group in zip(['train', 'validation', 'test'],
              [seeds[:a], seeds[a:b], seeds[b:]]) for s in group}
    arrays = {key: [] for key in ['observations', 'actions', 'split', 'row_index', 'seed', 'turn']}
    for _, game in df.groupby('game_id', sort=False):
        game = game.sort_values('turn')
        rows = game.to_dict('records')
        if rows[-1]['alive'] or list(game.turn) != list(range(len(game))):
            raise ValueError('Expected consecutive complete games starting at turn 0.')
        features = np.array([encode_observation(r) for r in rows[:-1]])
        actions = np.array([cfg.ACTIONS.index(r['direction']) for r in rows[:-1]])
        # Require the state AFTER the final target action to still be alive.
        # At t: history t-H+1..t; actions t..t+F-1; resulting states t+1..t+F.
        for t in range(cfg.HISTORY - 1, len(rows) - 1 - cfg.FUTURE):
            x, y = make_example(features, actions, t, cfg.HISTORY, cfg.FUTURE)
            if x.shape != (cfg.HISTORY, len(cfg.FEATURES)) or y.shape != (cfg.FUTURE,):
                raise ValueError('Check the observation and action slices in Step 1.')
            values = dict(observations=x, actions=y, split=splits[rows[t]['seed']],
                          row_index=game.index[t], seed=rows[t]['seed'], turn=t)
            for key, value in values.items():
                arrays[key].append(value)
    data = {key: np.asarray(value) for key, value in arrays.items()}
    if not len(data['actions']):
        raise ValueError('No windows; reduce HISTORY/FUTURE or record longer games.')
    cfg.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfg.DATA/'sequences.npz', **data)
    metadata = dict(history=cfg.HISTORY, future=cfg.FUTURE, features=cfg.FEATURES,
                    actions=cfg.ACTIONS, split_seed=cfg.SPLIT_SEED,
                    recording_sha256=fingerprint(cfg.RECORDING),
                    dataset_sha256=fingerprint(cfg.DATA/'sequences.npz'))
    (cfg.DATA/'metadata.json').write_text(json.dumps(metadata, indent=2))
    summary = pd.DataFrame({'split': data['split'], 'seed': data['seed']}).groupby('split').agg(
        windows=('seed', 'size'), games=('seed', 'nunique'))
    summary.to_csv(cfg.DATA/'split_summary.csv')
    print(summary.to_string())
    print('Inputs:', data['observations'].shape, 'Action labels:', data['actions'].shape)
    print('First target sequence:', [cfg.ACTIONS[a] for a in data['actions'][0]])
    return data


def load_data(opponent=False):

    data_path = (
        cfg.OPPONENT_DATA
        if opponent else cfg.DATA
    )

    recording_path = (
        cfg.OPPONENT_RECORDING
        if opponent else cfg.RECORDING
    )

    features = (
        cfg.OPPONENT_FEATURES
        if opponent else cfg.FEATURES
    )

    if (
        not (data_path / 'metadata.json').is_file()
        or not (data_path / 'sequences.npz').is_file()
    ):
        raise FileNotFoundError(
            'Prepare the observation/action sequences first.'
        )

    metadata = json.loads(
        (data_path / 'metadata.json').read_text()
    )

    expected = dict(
        history=cfg.HISTORY,
        future=cfg.FUTURE,
        features=features,
        actions=cfg.ACTIONS,
        split_seed=cfg.SPLIT_SEED,
        recording_sha256=fingerprint(recording_path),
        dataset_sha256=fingerprint(
            data_path / 'sequences.npz'
        )
    )

    if metadata != expected:
        raise ValueError(
            'Settings or recordings changed. '
            'Prepare sequences again and retrain.'
        )

    with np.load(data_path / 'sequences.npz') as archive:

        return {
            k: archive[k]
            for k in archive.files
        }, metadata


def train_cli(kind, model_class, opponent=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=cfg.EPOCHS)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('Use at least one epoch.')
    data, metadata = load_data(opponent=opponent)
    model_path = (
        cfg.OPPONENT_MODELS
        if opponent else cfg.MODELS
    )
    result_path = (
        cfg.OPPONENT_RESULTS
        if opponent else cfg.RESULTS
    )
    features = (
        cfg.OPPONENT_FEATURES
        if opponent else cfg.FEATURES
    )
    torch.set_num_threads(2)
    model_path.mkdir(
        parents=True,
        exist_ok=True
    )
    result_path.mkdir(
        parents=True,
        exist_ok=True
    )
    print('Opponent training:', opponent)
    print('Input features:', len(features))
    print('Model directory:', model_path)
    print('Results directory:', result_path)
    summaries = []
    histories = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = model_class(len(features), cfg.HIDDEN, cfg.FUTURE)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()
        loaders = {}
        for split in ['train', 'validation']:
            select = data['split'] == split
            dataset = TensorDataset(torch.from_numpy(data['observations'][select]),
                                    torch.from_numpy(data['actions'][select]))
            loaders[split] = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=split=='train',
                                       generator=torch.Generator().manual_seed(seed))
        best = float('inf')
        history = []
        started = time.perf_counter()
        for epoch in range(1, args.epochs+1):
            metrics = dict(epoch=epoch)
            for split, batches in loaders.items():
                model.train(split == 'train')
                loss_sum = correct = count = 0
                with torch.set_grad_enabled(split == 'train'):
                    for observations, actions in batches:
                        logits = model(observations)
                        loss = criterion(logits.reshape(-1, 4), actions.reshape(-1))
                        if split == 'train':
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), 1.)
                            optimizer.step()
                        loss_sum += loss.item()*actions.numel()
                        correct += (logits.argmax(-1) == actions).sum().item()
                        count += actions.numel()
                metrics[split+'_loss'] = loss_sum/count
                metrics[split+'_accuracy'] = correct/count
            history.append(metrics)
            if metrics['validation_loss'] < best:
                best, best_epoch = metrics['validation_loss'], epoch
                torch.save(dict(state_dict=model.state_dict(), kind=kind, hidden=cfg.HIDDEN,
                    metadata=metadata, seed=seed, epoch=epoch), model_path / f'{kind}_seed_{seed}.pt')
        table = pd.DataFrame(history)
        table.to_csv(result_path / f'{kind}_seed_{seed}_learning.csv', index=False)
        histories.append(table)
        summaries.append(dict(seed=seed, best_epoch=best_epoch, validation_nll=best,
                              parameters=sum(p.numel() for p in model.parameters()),
                              seconds=time.perf_counter()-started))
    pd.DataFrame(summaries).to_csv(result_path / f'{kind}_training.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for ax, metric in zip(axes, ['loss', 'accuracy']):
        for split, color in [('train', '#287ca2'), ('validation', '#bb563d')]:
            values = np.stack([h[split+'_'+metric] for h in histories])
            ax.plot(histories[0].epoch, values.mean(0), color=color, label=split)
            ax.fill_between(histories[0].epoch, values.min(0), values.max(0), color=color, alpha=.15)
        ax.set(xlabel='Epoch', ylabel='Action NLL' if metric=='loss' else 'Action accuracy')
        ax.legend()
    fig.suptitle(f'{kind.upper()} · mean and range across {len(histories)} training seed(s)')
    fig.savefig(result_path / f'{kind}_learning.png', dpi=150)
    plt.close(fig)
    print(pd.DataFrame(summaries).to_string(index=False))

def extract_opponent_trajectories(source, destination):

    import json
    import gzip
    from pathlib import Path
    from collections import defaultdict

    with Path(source).open(encoding='utf-8') as f:
        recordings = json.load(f)['data']

    games = defaultdict(list)

    for row in recordings:
        games[row['game_id']].append(row)

    trajectories = []

    for game_id, game_rows in games.items():

        game_rows.sort(key=lambda r: r['turn'])

        for index, row in enumerate(game_rows):

            state = row['state']
            board = state['board']
            our_snake = state['you']

            opponents = [
                snake
                for snake in board['snakes']
                if snake['id'] != our_snake['id']
            ]

            for opponent in opponents:

                action = None

                # Reconstruct the opponent's next action.
                if index + 1 < len(game_rows):

                    following = game_rows[index + 1]

                    if following['turn'] == row['turn'] + 1:

                        next_opponent = next(
                            (
                                snake
                                for snake in
                                following['state']['board']['snakes']
                                if snake['id'] == opponent['id']
                            ),
                            None
                        )

                        if next_opponent is not None:

                            dx = (
                                next_opponent['head']['x']
                                - opponent['head']['x']
                            )

                            dy = (
                                next_opponent['head']['y']
                                - opponent['head']['y']
                            )

                            delta = (dx, dy)

                            if delta in cfg.DELTAS:
                                action = cfg.ACTIONS[
                                    list(cfg.DELTAS).index(delta)
                                ]

                trajectories.append({
                    'game_id': game_id,
                    'seed': int(row['seed']),
                    'turn': int(row['turn']),
                    'opponent_id': opponent['id'],

                    'width': board['width'],
                    'height': board['height'],

                    # Opponent is the prediction subject.
                    'body': [
                        [p['x'], p['y']]
                        for p in opponent['body']
                    ],
                    'health': opponent['health'],
                    'length': opponent['length'],
                    'alive': True,

                    # Our snake is part of the environment.
                    'other_body': [
                        [p['x'], p['y']]
                        for p in our_snake['body']
                    ],
                    'other_health': our_snake['health'],
                    'other_length': our_snake['length'],

                    'food': [
                        [p['x'], p['y']]
                        for p in board['food']
                    ],

                    'hazards': [
                        [p['x'], p['y']]
                        for p in board.get('hazards', [])
                    ],

                    # Reconstructed opponent action.
                    'action': action
                })

    destination = Path(destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with gzip.open(
        destination, 'wt', encoding='utf-8'
    ) as f:
        json.dump(trajectories, f)

    return trajectories

def multiplayer_reachable_space(head, occupied, width, height):

    from collections import deque

    visited = {head}
    queue = deque([head])

    while queue:

        x, y = queue.popleft()

        for dx, dy in cfg.DELTAS:

            nx = x + dx
            ny = y + dy

            position = (nx, ny)

            if not (0 <= nx < width and 0 <= ny < height):
                continue

            if position in occupied:
                continue

            if position in visited:
                continue

            visited.add(position)
            queue.append(position)

    return len(visited) / (width * height)

def encode_opponent_observation(row):

    width = row['width']
    height = row['height']

    area = width * height
    max_distance = max(width + height - 2, 1)

    body = [tuple(p) for p in row['body']]
    other_body = [tuple(p) for p in row['other_body']]

    head = body[0]
    other_head = other_body[0]

    x, y = head
    ox, oy = other_head

    food = [tuple(p) for p in row['food']]

    def distance(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    # Locate food closest to the predicted opponent.
    nearest_food = min(
        food,
        key=lambda p: (distance(head, p), p[0], p[1])
    ) if food else head

    food_dx = nearest_food[0] - x
    food_dy = nearest_food[1] - y

    food_distance = distance(head, nearest_food)

    other_food_distance = (
        distance(other_head, nearest_food)
        if food else 0
    )

    safe = []
    space = []
    other_body_flags = []
    head_risk = []

    other_occupied = set(other_body)

    # Potential next head positions of our snake.
    other_possible_heads = {
        (ox + dx, oy + dy)
        for dx, dy in cfg.DELTAS
        if (
            0 <= ox + dx < width
            and 0 <= oy + dy < height
        )
    }

    for dx, dy in cfg.DELTAS:

        new_head = (x + dx, y + dy)

        in_bounds = (
            0 <= new_head[0] < width
            and 0 <= new_head[1] < height
        )

        eating = new_head in food

        # Account for the predicted opponent's tail movement.
        moved_body = [new_head] + body[:-1]

        if eating:
            moved_body.append(body[-1])

        self_collision = new_head in moved_body[1:]

        # Conservative approximation:
        # our snake's current body remains occupied.
        other_collision = new_head in other_occupied

        next_health = 100 if eating else row['health'] - 1

        is_safe = (
            in_bounds
            and not self_collision
            and not other_collision
            and next_health > 0
        )

        safe.append(float(is_safe))

        other_body_flags.append(
            float(other_collision)
        )

        # Reachable space after the candidate movement.
        if is_safe:

            occupied = (
                set(moved_body[1:])
                | other_occupied
            )

            available_space = multiplayer_reachable_space(
                new_head,
                occupied,
                width,
                height
            )

        else:
            available_space = 0.0

        space.append(available_space)

        # Potential fatal head-on collision.
        opponent_length = row['length'] + int(eating)

        other_next_length = (
            row['other_length'] + int(new_head in food)
        )

        dangerous_head = (
            new_head in other_possible_heads
            and other_next_length >= opponent_length
        )

        head_risk.append(float(dangerous_head))

    return np.array([

        # Original feature groups.
        x / max(width - 1, 1),
        y / max(height - 1, 1),

        food_dx / max(width - 1, 1),
        food_dy / max(height - 1, 1),

        row['health'] / 100,
        row['length'] / area,

        *safe,
        *space,

        # Additional multiplayer features.
        (ox - x) / max(width - 1, 1),
        (oy - y) / max(height - 1, 1),

        distance(head, other_head) / max_distance,

        row['other_health'] / 100,
        row['other_length'] / area,

        (row['length'] - row['other_length']) / area,

        other_food_distance / max_distance,

        (other_food_distance - food_distance)
        / max_distance,

        *other_body_flags,
        *head_risk], dtype=np.float32)
    
def prepare_opponent_sequences():

    import gzip
    from collections import defaultdict

    with gzip.open(
        cfg.OPPONENT_RECORDING,
        'rt',
        encoding='utf-8'
    ) as f:
        rows = json.load(f)


    seeds = np.array(
        sorted({row['seed'] for row in rows})
    )

    np.random.default_rng(
        cfg.SPLIT_SEED
    ).shuffle(seeds)

    a = int(0.70 * len(seeds))
    b = int(0.85 * len(seeds))

    splits = {
        int(seed): name
        for name, group in zip(
            ['train', 'validation', 'test'],
            [seeds[:a], seeds[a:b], seeds[b:]]
        )
        for seed in group
    }

    trajectories = defaultdict(list)

    for index, row in enumerate(rows):

        key = (
            row['game_id'],
            row['opponent_id']
        )

        trajectories[key].append((index, row))

    arrays = {
        key: []
        for key in [
            'observations',
            'actions',
            'split',
            'row_index',
            'seed',
            'turn'
        ]
    }

    for trajectory in trajectories.values():

        trajectory.sort(
            key=lambda item: item[1]['turn']
        )

        indices = [
            index for index, row in trajectory
        ]

        game_rows = [
            row for index, row in trajectory
        ]

        turns = [
            row['turn'] for row in game_rows
        ]

        if len(turns) != len(set(turns)):
            raise ValueError('Duplicate opponent turns.')

        features = np.array([
            encode_opponent_observation(row)
            for row in game_rows
        ], dtype=np.float32)

        actions = np.array([
            cfg.ACTIONS.index(row['action'])
            if row['action'] is not None
            else -1
            for row in game_rows
        ], dtype=np.int64)

        for t in range(
            cfg.HISTORY - 1,
            len(game_rows) - cfg.FUTURE
        ):

            start = t - cfg.HISTORY + 1
            end = t + cfg.FUTURE

            required_turns = list(range(
                turns[start],
                turns[start] + cfg.HISTORY + cfg.FUTURE
            ))

            if turns[start:end + 1] != required_turns:
                continue

            if np.any(actions[start:end] < 0):
                continue

            x = features[start:t + 1]
            y = actions[t:end]

            if x.shape != (
                cfg.HISTORY,
                len(cfg.OPPONENT_FEATURES)
            ):
                raise ValueError('Invalid feature shape.')

            if y.shape != (cfg.FUTURE,):
                raise ValueError('Invalid target shape.')

            values = {
                'observations': x,
                'actions': y,
                'split': splits[game_rows[t]['seed']],
                'row_index': indices[t],
                'seed': game_rows[t]['seed'],
                'turn': game_rows[t]['turn']
            }

            for key, value in values.items():
                arrays[key].append(value)

    data = {
        key: np.asarray(value)
        for key, value in arrays.items()
    }

    if not len(data['actions']):
        raise ValueError('No valid opponent windows.')

    cfg.OPPONENT_DATA.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset_path = (
        cfg.OPPONENT_DATA / 'sequences.npz'
    )

    np.savez_compressed(dataset_path, **data)

    metadata = dict(
        history=cfg.HISTORY,
        future=cfg.FUTURE,
        features=cfg.OPPONENT_FEATURES,
        actions=cfg.ACTIONS,
        split_seed=cfg.SPLIT_SEED,
        recording_sha256=fingerprint(
            cfg.OPPONENT_RECORDING
        ),
        dataset_sha256=fingerprint(
            dataset_path
        )
    )

    (cfg.OPPONENT_DATA / 'metadata.json').write_text(
        json.dumps(metadata, indent=2)
    )

    summary = pd.DataFrame({
        'split': data['split'],
        'seed': data['seed']
    }).groupby('split').agg(
        windows=('seed', 'size'),
        games=('seed', 'nunique')
    )

    summary.to_csv(
        cfg.OPPONENT_DATA / 'split_summary.csv'
    )

    print(summary.to_string())

    print('Inputs:', data['observations'].shape)
    print('Action labels:', data['actions'].shape)

    print('First target sequence:', [
        cfg.ACTIONS[a]
        for a in data['actions'][0]
    ])

    return data