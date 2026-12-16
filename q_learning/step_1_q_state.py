"""Task: encode one Battlesnake observation as a tuple of six small integers.

Return (safe_up, safe_down, safe_left, safe_right, food_x, food_y).
Use supplied safe_directions() for the first four flags (0 or 1).
For each food coordinate use 0=smaller, 1=equal, 2=larger than the head coordinate.
If there is no food, use (1, 1). With several apples select the nearest by
Manhattan distance, breaking ties by x and then y.

Do not put absolute coordinates, whole body lists or turn numbers in the key.
This will massively increase the number of observable states and make training very hard.
We will try this once we introduced deep reinforcement learning next week.
"""
from supplied_environment import safe_directions



def encode_state(observation):
    raise NotImplementedError('Complete encode_state in Step 1.')

def encode_state(observation):

    head = observation['you']['head']
    food = observation['board']['food']

    safety = safe_directions(observation)

    food_x = 1
    food_y = 1

    if food:

        nearest_food = min(
            food,
            key=lambda apple: (
                abs(apple['x'] - head['x'])
                + abs(apple['y'] - head['y']),
                apple['x'],
                apple['y']
            )
        )

        if nearest_food['x'] < head['x']:
            food_x = 0

        elif nearest_food['x'] > head['x']:
            food_x = 2

        # Encode relative y direction.
        if nearest_food['y'] < head['y']:
            food_y = 0

        elif nearest_food['y'] > head['y']:
            food_y = 2
    return (*safety, food_x, food_y)

def encode_state_health(observation):

    base_state = encode_state(observation)

    health = observation['you']['health']

    if health <= 25:
        health_bucket = 0

    elif health <= 60:
        health_bucket = 1

    else:
        health_bucket = 2

    return (*base_state, health_bucket)

def encode_state_project(observation):

    from collections import deque
    import settings as cfg

    base_state = encode_state_health(observation)

    board = observation['board']
    snake = observation['you']

    width = board['width']
    height = board['height']

    head = (snake['head']['x'], snake['head']['y'])

    body = [
        (point['x'], point['y'])
        for point in snake['body']
    ]

    food = [
        (point['x'], point['y'])
        for point in board['food']
    ]

    distance = min(
        (
            abs(x - head[0]) + abs(y - head[1])
            for x, y in food
        ),
        default=0
    )

    if distance <= 2:
        distance_bucket = 0

    elif distance <= 5:
        distance_bucket = 1

    else:
        distance_bucket = 2

    spaces = [0, 0, 0, 0]

    for action, (dx, dy) in enumerate(cfg.DELTAS):

        if not base_state[action]:
            continue

        target = (head[0] + dx, head[1] + dy)

        moved_body = [target] + body[:-1]

        if target in food:
            moved_body.append(moved_body[-1])

        occupied = set(moved_body[1:])

        visited = {target}
        queue = deque([target])

        while queue:

            x, y = queue.popleft()

            for sx, sy in cfg.DELTAS:

                nx, ny = x + sx, y + sy

                if (
                    0 <= nx < width
                    and 0 <= ny < height
                    and (nx, ny) not in occupied
                    and (nx, ny) not in visited
                ):
                    visited.add((nx, ny))
                    queue.append((nx, ny))

        spaces[action] = len(visited)

    best_space = 4

    if max(spaces) > 0:
        best_space = spaces.index(max(spaces))

    return (*base_state, distance_bucket, best_space)

if __name__ == '__main__':
    from supplied_environment import SoloBattlesnake
    observation, _ = SoloBattlesnake().reset(seed=7)
    key = encode_state(observation)
    print('Encoded observation:', key)
    assert len(key) == 6 and all(0 <= k < n for k,n in zip(key, (2,2,2,2,3,3)))
    print('Maximum: 144 encoded states and 576 state-action values.')
