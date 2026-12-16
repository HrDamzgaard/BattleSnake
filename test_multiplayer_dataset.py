
import numpy as np

from step_0_state_attributes import (
    load_dataframe,
    state_to_attributes,
    INPUT_COLUMNS,
    ACTIONS,
)

# OPTIONAL TASK 4F [PENDING]:
# Validate multiplayer training data.

df = load_dataframe("data/rule_moves_v5.json")

print("Recorded games:", df["game_id"].nunique())
print("Unique seeds:", df["seed"].nunique())
print("Recorded decisions:", len(df))
print("Input features:", len(INPUT_COLUMNS))
print("Missing values:", df[INPUT_COLUMNS].isna().sum().sum())

# Validate dataset structure.
assert df["game_id"].nunique() == 50
assert df["seed"].nunique() == 50
assert len(df) == 7032
assert len(INPUT_COLUMNS) == 23
assert not df[INPUT_COLUMNS].isna().any().any()
assert df["direction"].isin(ACTIONS).all()
assert np.isfinite(df[INPUT_COLUMNS].to_numpy(dtype=float)).all()

# Prevent overlap with evaluation games.
assert not set(df["seed"]) & set(range(1000, 1010))

# Validate multiplayer game states.
snake_counts = df["state"].apply(
    lambda state: len(state["board"]["snakes"])
)

snake_ids = df["state"].apply(
    lambda state: state["you"]["id"]
)

game_starts = df[df["turn"] == 0]

print("\nMultiplayer validation:")
print("Recorded game starts:", len(game_starts))
print("States with two snakes:", (snake_counts == 2).sum())
print("States with one snake:", (snake_counts == 1).sum())
print("Duplicate turns:", df.duplicated(["game_id", "turn"]).sum())

# Every game must start with two snakes.
assert len(game_starts) == 50

assert game_starts["state"].apply(
    lambda state: len(state["board"]["snakes"]) == 2
).all()

assert snake_counts.between(1, 2).all()

# Verify that only one snake is recorded per game.
recorded_snakes = snake_ids.groupby(df["game_id"]).nunique()

assert (recorded_snakes == 1).all()
assert not df.duplicated(["game_id", "turn"]).any()

print("Only one snake recorded per game: Passed")

# Validate feature calculations.
print("\nBFS and Flood Fill statistics:")

for direction in ACTIONS:
    space = df[f"space_{direction}"]
    bfs = df[f"bfs_{direction}"]

    print(f"\nDirection: {direction}")
    print("Maximum space:", space.max())
    print("Average space:", round(space.mean(), 2))
    print("Minimum BFS distance:", bfs.min())
    print("Average BFS distance:", round(bfs.mean(), 2))

    assert space.max() > 4
    assert space.between(0, 121).all()
    assert bfs.between(1, 122).all()

    blocked = df[f"safe_{direction}"] == 0

    assert (space[blocked] == 0).all()
    assert (bfs[blocked] == 122).all()

# Verify recorded features against current implementation.
print("\nVerifying recorded feature consistency...")

for _, row in df.sample(n=100, random_state=42).iterrows():
    attributes = state_to_attributes(row["state"])

    for column in INPUT_COLUMNS:
        assert row[column] == attributes[column], (
            f"Incorrect recorded attribute: {column}"
        )

print("All 100 sampled states match the current implementation.")

print("\nAction distribution:")
print(df["direction"].value_counts())

print("\nAll V5 multiplayer validation checks passed.")
