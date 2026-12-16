
import argparse
import copy
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import torch
import cnn_config as config

DELTAS = {
    'up': (0, 1),
    'down': (0, -1),
    'left': (-1, 0),
    'right': (1, 0),
}


ACTIONS = ['up',
           'down',
           'left',
           'right']

BOARD_WIDTH = BOARD_HEIGHT = 11
CHANNELS = [
    'my_head',
    'my_body',
    'food',
    'health',
    'board',
    
    'my_length',
    'opponent_head',
    'opponent_body',
    
    'my_body_duration',
    'opponent_body_duration',
    'safe_moves',
    'reachable_space',
    'direction_space',
    'food_distance',
    'hazards',
]
INPUT_SHAPE = (len(CHANNELS), BOARD_HEIGHT, BOARD_WIDTH)
ENCODING_VERSION = 5 #Extended spatial state representation.


def cnn_state_to_attributes(state):
    """Return float32 input[channel, y, x] in absolute board coordinates.

    Occupancy planes contain 0/1. Health is repeated over the board as health/100.
    Up increases y; use origin='lower' when plotting this top-down board view.
    The full 11x11 board is included, with no crop or head-relative translation.
    The board plane contains 1, distinguishing board cells from zero padding.
    All current body cells, including the head and tail, are marked as occupied.
    """
    board, snake = state['board'], state['you']
    
    if (board['height'], board['width']) != (BOARD_HEIGHT, BOARD_WIDTH):
        raise ValueError(f'This exercise expects a {BOARD_WIDTH}x{BOARD_HEIGHT} board.')
    inputs = torch.zeros(INPUT_SHAPE, dtype=torch.float32)
    
    def cnn_mark(channel, positions):
        for p in positions:
            x, y = p['x'], p['y']
            if not (0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT):
                raise ValueError('Only encode live board positions inside the board.')
            inputs[CHANNELS.index(channel), y, x] = 1
            
    def cnn_mark_body_duration(channel, body):
        matrix = inputs[CHANNELS.index(channel)]
        snake_length = len(body)
        board_area = BOARD_WIDTH * BOARD_HEIGHT

        for index, part in enumerate(body):

            x = part['x']
            y = part['y']

            if 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT:

                duration = (snake_length - index) / board_area

                matrix[y, x] = max(
                    matrix[y, x].item(),
                    duration
                )
    
    def cnn_flood_fill(start, occupied):

        x, y = start

        # Reject positions outside the board.
        if not (0 <= x < BOARD_WIDTH and
                0 <= y < BOARD_HEIGHT):
            return set()

        # Reject occupied starting positions.
        if start in occupied:
            return set()

        queue = deque([start])
        visited = {start}

        while queue:

            x, y = queue.popleft()

            for dx, dy in DELTAS.values():

                new_x = x + dx
                new_y = y + dy
                new_position = (new_x, new_y)

                # Check board boundaries.
                if not (0 <= new_x < BOARD_WIDTH and
                        0 <= new_y < BOARD_HEIGHT):
                    continue

                # Avoid occupied cells.
                if new_position in occupied:
                    continue

                # Avoid revisiting cells.
                if new_position in visited:
                    continue

                visited.add(new_position)
                queue.append(new_position)

        return visited

    def cnn_food_distances(food_positions, occupied):

        distances = {}
        queue = deque()

        # Start BFS from every available food position.
        for food in food_positions:

            position = (food['x'], food['y'])
            x, y = position

            if not (0 <= x < BOARD_WIDTH and
                    0 <= y < BOARD_HEIGHT):
                continue

            if position in occupied:
                continue

            if position not in distances:
                distances[position] = 0
                queue.append(position)

        # Expand outward from all food positions.
        while queue:

            x, y = queue.popleft()
            current_distance = distances[(x, y)]

            for dx, dy in DELTAS.values():

                new_x = x + dx
                new_y = y + dy
                new_position = (new_x, new_y)

                # Check board boundaries.
                if not (0 <= new_x < BOARD_WIDTH and
                        0 <= new_y < BOARD_HEIGHT):
                    continue

                # Avoid snake bodies.
                if new_position in occupied:
                    continue

                # Avoid revisiting positions.
                if new_position in distances:
                    continue

                distances[new_position] = current_distance + 1
                queue.append(new_position)

        return distances

    cnn_mark('my_head', snake['body'][:1])
    
    cnn_mark('my_body', snake['body'])
    
    cnn_mark_body_duration('my_body_duration', snake['body'])
    
    cnn_mark('food', board['food'])
    
    cnn_mark('hazards', board.get('hazards', []))
    
    inputs[CHANNELS.index('health')].fill_(snake['health'] / 100.0)
    inputs[CHANNELS.index('board')].fill_(1)
    
    snake_length = len(snake['body'])
    board_area = BOARD_WIDTH * BOARD_HEIGHT
    
    inputs[CHANNELS.index('my_length')].fill_(snake_length / board_area)
    
    # Encoded opponent postions
    for opponent in board['snakes']:
    
        if opponent['id'] == snake['id']:
            continue

        cnn_mark('opponent_head', opponent['body'][:1])

        cnn_mark('opponent_body', opponent['body'])

        cnn_mark_body_duration('opponent_body_duration', opponent['body'])
    
    head = snake['head']

    # Collect all occupied cells.
    occupied = {
        (part['x'], part['y'])
        for current_snake in board['snakes']
        for part in current_snake['body']
    }

    board_area = BOARD_WIDTH * BOARD_HEIGHT

    safe_matrix = inputs[CHANNELS.index('safe_moves')]
    reachable_matrix = inputs[CHANNELS.index('reachable_space')]
    space_matrix = inputs[CHANNELS.index('direction_space')]

    all_reachable = set()

    for direction, (dx, dy) in DELTAS.items():

        new_x = head['x'] + dx
        new_y = head['y'] + dy

        destination = (new_x, new_y)

        # Check board boundaries.
        if not (0 <= new_x < BOARD_WIDTH and
                0 <= new_y < BOARD_HEIGHT):
            continue

        # Check body collisions.
        if destination in occupied:
            continue

        # Mark the destination as geometrically safe.
        safe_matrix[new_y, new_x] = 1

        # Calculate reachable space from this destination.
        reachable = cnn_flood_fill(destination, occupied)

        # Encode normalized reachable area.
        space_matrix[new_y, new_x] = (
            len(reachable) / board_area
        )

        # Combine reachable positions from all safe moves.
        all_reachable.update(reachable)

    # Mark all accessible board positions.
    for x, y in all_reachable:
        reachable_matrix[y, x] = 1

    food_distance_matrix = inputs[
        CHANNELS.index('food_distance')
    ]

    # Use 1 for occupied cells or unreachable food.
    food_distance_matrix.fill_(1.0)

    distances = cnn_food_distances(
        board['food'],
        occupied
    )

    for (x, y), distance in distances.items():

        food_distance_matrix[y, x] = (
            distance / board_area
        )

    return inputs


def cnn_make_training_example(game_state, direction, *, label_source, seed=None):
    if direction not in ACTIONS:
        raise ValueError(f'Unknown direction: {direction}')
    return copy.deepcopy({
        # JSON stores nested lists; Step 2 restores a float32 tensor.
        'tensor': cnn_state_to_attributes(game_state).tolist(),
        'channels': CHANNELS.copy(), 'encoding_version': ENCODING_VERSION,
        'game_id': game_state['game']['id'], 'turn': game_state['turn'],
        'seed': seed, 'direction': direction, 'label_source': label_source,
        'state': game_state,
    })


def cnn_dataframe_to_tensors(df):
    """Stack DataFrame examples into (N,C,H,W), with integer action labels."""
    required = {'tensor', 'channels', 'encoding_version', 'game_id', 'turn', 'direction', 'state'}
    if required - set(df.columns):
        raise ValueError('This is not a CNN dataset. Record a new dataset with Step 1.')
    if df.empty:
        raise ValueError('Record some decisions in Step 1 first.')
    if not df.direction.isin(ACTIONS).all() or df.duplicated(['game_id', 'turn']).any():
        raise ValueError('Invalid direction labels or duplicate game/turn pairs.')
    if not df.channels.apply(lambda names: list(names) == CHANNELS).all() or not (
            df.encoding_version == ENCODING_VERSION).all():
        raise ValueError('Recorded encoding differs from Step 0. Re-encode the saved states or record a new dataset.')
    arrays = np.asarray(df['tensor'].tolist(), dtype=np.float32)
    if arrays.shape != (len(df), *INPUT_SHAPE) or not np.isfinite(arrays).all():
        raise ValueError(f'Expected finite inputs shaped (N, {INPUT_SHAPE}).')
    x = torch.from_numpy(arrays)
    y = torch.tensor(df.direction.map(ACTIONS.index).to_numpy(), dtype=torch.long)
    return x, y


def cnn_load_dataframe(path):
    df = pd.read_json(Path(path), orient='table')
    cnn_dataframe_to_tensors(df)  # Refuse incompatible encodings before appending/training.
    return df


def cnn_reencode_dataframe(df):
    """Reuse the exact states, labels and game split; never call the teacher again."""
    if 'state' not in df:
        raise ValueError('Re-encoding requires the original game state in every row.')
    result = df.copy(deep=True)
    result['tensor'] = [cnn_state_to_attributes(state).tolist() for state in df.state]
    result['channels'] = [CHANNELS.copy() for _ in range(len(df))]
    result['encoding_version'] = ENCODING_VERSION
    cnn_dataframe_to_tensors(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Re-encode saved states without playing new games.')
    parser.add_argument('--source', default=config.PROJECT_DIR/'data'/'rule_tensor_moves.json')
    parser.add_argument('--output', default=config.DATA_PATH)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error(f'{path} already exists. Choose a new --output filename.')
    df = cnn_reencode_dataframe(pd.read_json(args.source, orient='table'))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient='table', index=False, indent=2)
    df.drop(columns=['state', 'tensor', 'channels']).to_csv(path.with_suffix('.csv'), index=False)
    print(f'Re-encoded {len(df)} decisions into {path}. Original data is unchanged.')
