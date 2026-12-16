
import torch
from pathlib import Path
from collections import Counter

from step_0_cnn_state_attributes import (
    ACTIONS,
    CHANNELS,
    INPUT_SHAPE,
    ENCODING_VERSION,
    cnn_load_dataframe,
    cnn_dataframe_to_tensors,
    cnn_state_to_attributes,
)

DATA_PATH = Path("data/cnn_global_moves_v5.json")

EXPECTED_GAMES = 50
EXPECTED_DECISIONS = 7036
EXPECTED_SEEDS = set(range(201, 251))

# 1. Load and convert dataset.
df = cnn_load_dataframe(DATA_PATH)
x, y = cnn_dataframe_to_tensors(df)

print("=== DATASET INFORMATION ===")

print("Dataset:", DATA_PATH)
print("Recorded decisions:", len(df))
print("Recorded games:", df["game_id"].nunique())
print("Unique seeds:", df["seed"].nunique())
print("Seeds:", sorted(int(seed) for seed in df["seed"].unique()))
print("Encoding version:", ENCODING_VERSION)
print("Channels:", CHANNELS)

# 2. Validate dataset structure.
assert len(df) == EXPECTED_DECISIONS
assert df["game_id"].nunique() == EXPECTED_GAMES
assert set(df["seed"]) == EXPECTED_SEEDS

SOLO_EVALUATION_SEEDS = set(range(1000, 1010))
MULTIPLAYER_EVALUATION_SEEDS = set(range(2001, 2051))

assert set(df["seed"]).isdisjoint(SOLO_EVALUATION_SEEDS)
assert set(df["seed"]).isdisjoint(MULTIPLAYER_EVALUATION_SEEDS)

print("No overlap between training and evaluation seeds.")

assert len(CHANNELS) == 15
assert INPUT_SHAPE == (15, 11, 11)
assert ENCODING_VERSION == 5

assert tuple(x.shape) == (len(df), *INPUT_SHAPE)
assert tuple(y.shape) == (len(df),)

assert x.dtype == torch.float32
assert y.dtype == torch.long

assert torch.isfinite(x).all()
assert ((x >= 0) & (x <= 1)).all()

assert not df.duplicated(["game_id", "turn"]).any()
assert df["direction"].isin(ACTIONS).all()
assert ((y >= 0) & (y < len(ACTIONS))).all()

print("\n=== TENSOR INFORMATION ===")

print("Input shape:", tuple(x.shape))
print("Target shape:", tuple(y.shape))
print("Input data type:", x.dtype)
print("Target data type:", y.dtype)
print("Total input values:", x.numel())

# 3. Validate recorded players.
print("\n=== MULTIPLAYER VALIDATION ===")

snake_counts = Counter(
    len(state["board"]["snakes"])
    for state in df["state"]
)

for count, frequency in sorted(snake_counts.items()):
    print(f"States with {count} snakes: {frequency}")

assert set(snake_counts).issubset({1, 2})
assert snake_counts[2] > 0

# Only one snake should be recorded per game.
for game_id, game_rows in df.groupby("game_id"):

    recorded_snakes = {
        state["you"]["id"]
        for state in game_rows["state"]
    }

    assert len(recorded_snakes) == 1

    first_state = game_rows.sort_values("turn").iloc[0]["state"]

    assert len(first_state["board"]["snakes"]) == 2

print("Only one snake recorded per game.")
print("All games started with two snakes.")

# 4. Validate individual channels.
print("\n=== CHANNEL STATISTICS ===")

for index, channel in enumerate(CHANNELS):

    values = x[:, index]

    print(f"\nChannel: {channel}")
    print("Minimum:", values.min().item())
    print("Maximum:", values.max().item())
    print("Mean:", round(values.mean().item(), 6))

# 5. Validate opponent channels.
print("\n=== OPPONENT CHANNEL VALIDATION ===")

opponent_head = x[:, CHANNELS.index("opponent_head")]
opponent_body = x[:, CHANNELS.index("opponent_body")]
opponent_duration = x[:, CHANNELS.index("opponent_body_duration")]

assert opponent_head.sum().item() > 0
assert opponent_body.sum().item() > 0
assert opponent_duration.sum().item() > 0

assert torch.equal(
    opponent_duration > 0,
    opponent_body == 1
)

for index, state in enumerate(df["state"]):

    own_id = state["you"]["id"]

    opponents = [
        snake
        for snake in state["board"]["snakes"]
        if snake["id"] != own_id
    ]

    expected_head = torch.zeros((11, 11))
    expected_body = torch.zeros((11, 11))
    expected_duration = torch.zeros((11, 11))

    for opponent in opponents:

        head = opponent["body"][0]

        expected_head[head["y"], head["x"]] = 1

        length = len(opponent["body"])

        for position, part in enumerate(opponent["body"]):

            px = part["x"]
            py = part["y"]

            expected_body[py, px] = 1

            duration_value = (length - position) / 121

            expected_duration[py, px] = max(
                expected_duration[py, px].item(),
                duration_value
            )

    assert torch.equal(
        opponent_head[index],
        expected_head
    )

    assert torch.equal(
        opponent_body[index],
        expected_body
    )

    assert torch.allclose(
        opponent_duration[index],
        expected_duration,
        atol=1e-6
    )

print("Opponent head positions validated.")
print("Opponent body positions validated.")
print("Opponent occupancy duration validated.")

# 6. Validate collision detection and pathfinding.
print("\n=== EXTENDED CHANNEL VALIDATION ===")

my_head = x[:, CHANNELS.index("my_head")]
my_body = x[:, CHANNELS.index("my_body")]
my_duration = x[:, CHANNELS.index("my_body_duration")]

safe = x[:, CHANNELS.index("safe_moves")]
reachable = x[:, CHANNELS.index("reachable_space")]
space = x[:, CHANNELS.index("direction_space")]

food = x[:, CHANNELS.index("food")]
food_distance = x[:, CHANNELS.index("food_distance")]
hazards = x[:, CHANNELS.index("hazards")]

# Combine our own body and opponent bodies.
occupied = (my_body == 1) | (opponent_body == 1)

assert (my_head.sum(dim=(1, 2)) == 1).all()
assert (x[:, CHANNELS.index("board")] == 1).all()

assert torch.equal(my_duration > 0, my_body == 1)

# Safe moves must be binary.
assert ((safe == 0) | (safe == 1)).all()

safe_counts = safe.sum(dim=(1, 2))

assert (safe_counts <= 4).all()

# Both own body and opponent bodies must be avoided.
assert (safe[occupied] == 0).all()
assert (reachable[occupied] == 0).all()

assert (reachable[safe == 1] == 1).all()
assert torch.equal(space > 0, safe == 1)

# BFS must also avoid opponent bodies.
assert (food_distance[occupied] == 1).all()

assert (
    food_distance[(food == 1) & (~occupied)] == 0
).all()

# Regular standard games contain no hazards.
assert (hazards == 0).all()

reachable_counts = reachable.sum(dim=(1, 2))

print("Minimum safe moves:", safe_counts.min().item())
print("Maximum safe moves:", safe_counts.max().item())
print("Mean safe moves:", safe_counts.mean().item())

print("Minimum reachable cells:", reachable_counts.min().item())
print("Maximum reachable cells:", reachable_counts.max().item())
print("Mean reachable cells:", reachable_counts.mean().item())

print(
    "States without safe moves:",
    (safe_counts == 0).sum().item()
)

print("Mean normalized food distance:", food_distance.mean().item())

print("All extended multiplayer channel tests passed.")

# 7. Validate action distribution.
print("\n=== ACTION DISTRIBUTION ===")

for index, action in enumerate(ACTIONS):

    count = (y == index).sum().item()
    percentage = count / len(df) * 100

    print(f"{action}: {count} ({percentage:.2f}%)")

# 8. Re-encode up to 100 sampled states.
print("\n=== ENCODING CONSISTENCY ===")

sample_count = min(100, len(df))

samples = df.sample(
    n=sample_count,
    random_state=42
)

for _, row in samples.iterrows():

    original_tensor = torch.tensor(
        row["tensor"],
        dtype=torch.float32
    )

    recalculated_tensor = cnn_state_to_attributes(
        row["state"]
    )

    assert torch.allclose(
        original_tensor,
        recalculated_tensor,
        atol=1e-6
    )

print(f"{sample_count} sampled states successfully re-encoded.")

# 9. Final validation.
print("\n=== VALIDATION COMPLETE ===")

print("Missing tensor values:", torch.isnan(x).sum().item())

print(
    "Duplicate decisions:",
    df.duplicated(["game_id", "turn"]).sum()
)

print("All CNN multiplayer dataset validation tests passed.")