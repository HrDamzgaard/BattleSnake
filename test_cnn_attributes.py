
import torch

from step_0_cnn_state_attributes import (
    cnn_state_to_attributes,
    CHANNELS,
    INPUT_SHAPE,
)

body = [
    {"x": 4, "y": 5},
    {"x": 3, "y": 5},
    {"x": 2, "y": 5},
    {"x": 2, "y": 4},
]

snake = {
    "id": "test-snake",
    "health": 80,
    "length": len(body),
    "head": body[0],
    "body": body,
}

test_state = {
    "game": {"id": "test-game"},
    "turn": 7,
    "board": {
        "width": 11,
        "height": 11,
        "food": [
            {"x": 7, "y": 8},
            {"x": 8, "y": 2},
        ],
        "hazards": [],
        "snakes": [snake],
    },
    "you": snake,
}

# Convert the state into a CNN input tensor.
inputs = cnn_state_to_attributes(test_state)

print("Channels:", CHANNELS)
print("Expected shape:", INPUT_SHAPE)
print("Actual shape:", tuple(inputs.shape))
print("Data type:", inputs.dtype)
print("Total input values:", inputs.numel())

print("\nChannel statistics:")

for index, channel in enumerate(CHANNELS):
    matrix = inputs[index]

    print(f"\nChannel: {channel}")
    print("Minimum:", matrix.min().item())
    print("Maximum:", matrix.max().item())
    print("Sum:", round(matrix.sum().item(), 2))

# Validate tensor structure.
assert tuple(inputs.shape) == (15, 11, 11)
assert inputs.dtype == torch.float32
assert torch.isfinite(inputs).all()

# Validate head position.
head = inputs[CHANNELS.index("my_head")]

assert head[5, 4].item() == 1
assert head.sum().item() == 1

# Validate body positions.
body_matrix = inputs[CHANNELS.index("my_body")]

assert body_matrix.sum().item() == 4

for part in body:
    assert body_matrix[part["y"], part["x"]].item() == 1

# Validate food positions.
food = inputs[CHANNELS.index("food")]

assert food[8, 7].item() == 1
assert food[2, 8].item() == 1
assert food.sum().item() == 2

# Validate normalized health.
health = inputs[CHANNELS.index("health")]

assert torch.allclose(
    health,
    torch.full((11, 11), 0.8),
)

# Validate board representation.
board = inputs[CHANNELS.index("board")]

assert (board == 1).all()
assert board.sum().item() == 121

length_matrix = inputs[CHANNELS.index("my_length")]

assert torch.allclose(
    length_matrix,
    torch.full((11, 11), 4 / 121),
)

# Test opponent channels in solo mode.
assert inputs[CHANNELS.index("opponent_head")].sum().item() == 0
assert inputs[CHANNELS.index("opponent_body")].sum().item() == 0

print("\nAll solo CNN attribute tests passed.")

# Create an opponent for multiplayer testing.
opponent_body = [
    {"x": 7, "y": 6},
    {"x": 8, "y": 6},
    {"x": 8, "y": 7},
    {"x": 8, "y": 8},
    {"x": 9, "y": 8},
]

opponent = {
    "id": "test-opponent",
    "health": 70,
    "length": len(opponent_body),
    "head": opponent_body[0],
    "body": opponent_body,
}

# Add opponent to the board.
test_state["board"]["snakes"].append(opponent)

# Encode multiplayer state.
multiplayer_inputs = cnn_state_to_attributes(test_state)

assert tuple(multiplayer_inputs.shape) == (15, 11, 11)
assert torch.isfinite(multiplayer_inputs).all()

enemy_head = multiplayer_inputs[CHANNELS.index("opponent_head")]
enemy_body = multiplayer_inputs[CHANNELS.index("opponent_body")]

# Verify opponent head.
assert enemy_head[6, 7].item() == 1
assert enemy_head.sum().item() == 1

# Verify opponent body.
assert enemy_body.sum().item() == 5

for part in opponent_body:
    assert enemy_body[part["y"], part["x"]].item() == 1

# Ensure our own snake is not encoded as an opponent.
assert enemy_head[5, 4].item() == 0
assert enemy_body[5, 4].item() == 0

# Ensure the original five channels remain unchanged.
assert torch.equal(inputs[:5], multiplayer_inputs[:5])

print("\nMultiplayer channel statistics:")
print("Opponent head sum:", enemy_head.sum().item())
print("Opponent body sum:", enemy_body.sum().item())
print("Tensor shape:", tuple(multiplayer_inputs.shape))

print("\nAll multiplayer CNN attribute tests passed.")
print("All eight CNN channels validated successfully.")

print("\n=== BODY DURATION TESTS ===")

duration = inputs[CHANNELS.index("my_body_duration")]

for index, part in enumerate(body):

    expected = (len(body) - index) / 121
    actual = duration[part["y"], part["x"]].item()

    assert abs(actual - expected) < 1e-6

    print(
        f"Segment {index}: "
        f"expected={expected:.6f}, actual={actual:.6f}"
    )

assert abs(duration.sum().item() - 10 / 121) < 1e-6

# No opponents in the solo state.
assert inputs[
    CHANNELS.index("opponent_body_duration")
].sum().item() == 0

# Validate opponent body duration.
enemy_duration = multiplayer_inputs[
    CHANNELS.index("opponent_body_duration")
]

for index, part in enumerate(opponent_body):

    expected = (len(opponent_body) - index) / 121
    actual = enemy_duration[part["y"], part["x"]].item()

    assert abs(actual - expected) < 1e-6

assert abs(enemy_duration.sum().item() - 15 / 121) < 1e-6

print("Body duration tests passed.")

print("\n=== SAFE MOVES AND FLOOD FILL TESTS ===")

safe = inputs[CHANNELS.index("safe_moves")]
reachable = inputs[CHANNELS.index("reachable_space")]
space = inputs[CHANNELS.index("direction_space")]

# Validate safe neighboring cells.
assert safe[6, 4].item() == 1  # Up
assert safe[4, 4].item() == 1  # Down
assert safe[5, 3].item() == 0  # Left
assert safe[5, 5].item() == 1  # Right

assert safe.sum().item() == 3

# Validate reachable area.
assert reachable.sum().item() == 117

# Body cells must not be reachable.
for part in body:
    assert reachable[part["y"], part["x"]].item() == 0

# Validate directional space.
expected_space = 117 / 121

assert abs(space[6, 4].item() - expected_space) < 1e-6
assert abs(space[4, 4].item() - expected_space) < 1e-6
assert space[5, 3].item() == 0
assert abs(space[5, 5].item() - expected_space) < 1e-6

assert torch.count_nonzero(space).item() == 3

print("Safe destinations:", safe.sum().item())
print("Reachable cells:", reachable.sum().item())
print("Normalized directional space:", expected_space)

# Validate multiplayer reachable area.
multiplayer_reachable = multiplayer_inputs[
    CHANNELS.index("reachable_space")
]

assert multiplayer_reachable.sum().item() == 112

for part in opponent_body:
    assert multiplayer_reachable[
        part["y"], part["x"]
    ].item() == 0

print("Multiplayer reachable cells:",
      multiplayer_reachable.sum().item())

print("Safe moves and Flood Fill tests passed.")

print("\n=== BFS FOOD DISTANCE TESTS ===")

food_distance = inputs[
    CHANNELS.index("food_distance")
]

# Food positions must have distance zero.
assert food_distance[8, 7].item() == 0
assert food_distance[2, 8].item() == 0

# Neighboring cells must have distance one.
assert abs(food_distance[8, 6].item() - 1 / 121) < 1e-6
assert abs(food_distance[2, 9].item() - 1 / 121) < 1e-6

# Validate distances from safe destinations.
assert abs(food_distance[6, 4].item() - 5 / 121) < 1e-6
assert abs(food_distance[4, 4].item() - 6 / 121) < 1e-6
assert abs(food_distance[5, 5].item() - 5 / 121) < 1e-6

# Occupied positions must have value one.
for part in body:
    assert food_distance[part["y"], part["x"]].item() == 1

assert ((food_distance >= 0) & (food_distance <= 1)).all()

print("Up food distance:", food_distance[6, 4].item() * 121)
print("Down food distance:", food_distance[4, 4].item() * 121)
print("Right food distance:", food_distance[5, 5].item() * 121)

print("BFS food distance tests passed.")

print("\n=== HAZARD TESTS ===")

# Original state contains no hazards.
assert inputs[CHANNELS.index("hazards")].sum().item() == 0

# Add two artificial hazards.
test_state["board"]["hazards"] = [
    {"x": 0, "y": 0},
    {"x": 10, "y": 10},
]

hazard_inputs = cnn_state_to_attributes(test_state)

hazards = hazard_inputs[CHANNELS.index("hazards")]

assert hazards[0, 0].item() == 1
assert hazards[10, 10].item() == 1
assert hazards.sum().item() == 2

print("Hazard positions:", hazards.sum().item())

print("Hazard tests passed.")

print("\n=== EDGE CASE TESTS ===")

# Test a state without food.
test_state["board"]["food"] = []

no_food_inputs = cnn_state_to_attributes(test_state)

assert (
    no_food_inputs[CHANNELS.index("food_distance")] == 1
).all()

print("No-food test passed.")

# Test overlapping body segments.
snake["body"] = [
    {"x": 5, "y": 5},
    {"x": 5, "y": 5},
    {"x": 5, "y": 5},
]

snake["head"] = snake["body"][0]
snake["length"] = 3

test_state["board"]["snakes"] = [snake]
test_state["board"]["hazards"] = []

overlap_inputs = cnn_state_to_attributes(test_state)

overlap_duration = overlap_inputs[
    CHANNELS.index("my_body_duration")
]

assert abs(
    overlap_duration[5, 5].item() - 3 / 121
) < 1e-6

assert overlap_inputs[
    CHANNELS.index("my_body")
].sum().item() == 1

print("Overlapping body segments test passed.")

# Create a wall of occupied cells separating the board.
wall_body = [
    {"x": 5, "y": y}
    for y in range(11)
]

wall_snake = {
    "id": "test-wall",
    "health": 100,
    "length": len(wall_body),
    "head": wall_body[0],
    "body": wall_body,
}

snake["body"] = [
    {"x": 2, "y": 5},
    {"x": 1, "y": 5},
    {"x": 0, "y": 5},
]

snake["head"] = snake["body"][0]
snake["length"] = 3

test_state["board"]["snakes"] = [snake, wall_snake]

# All food is on the other side of the wall.
test_state["board"]["food"] = [
    {"x": 8, "y": 5}
]

blocked_inputs = cnn_state_to_attributes(test_state)

blocked_reachable = blocked_inputs[
    CHANNELS.index("reachable_space")
]

blocked_food = blocked_inputs[
    CHANNELS.index("food_distance")
]

# 5 columns * 11 rows - 3 own body cells.
assert blocked_reachable.sum().item() == 52

# No cells beyond the wall should be reachable.
assert (blocked_reachable[:, 6:] == 0).all()

# Food cannot be reached from the left side.
assert (blocked_food[:, :5] == 1).all()

assert blocked_food[5, 8].item() == 0

print("Disconnected region test passed.")
print("Unreachable food test passed.")

# Final tensor validation.
for tensor in [
    inputs,
    multiplayer_inputs,
    hazard_inputs,
    no_food_inputs,
    overlap_inputs,
    blocked_inputs,
]:
    assert tuple(tensor.shape) == (15, 11, 11)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert ((tensor >= 0) & (tensor <= 1)).all()

print("\nAll 15 CNN channels validated successfully.")