
import numpy as np

from step_0_state_attributes import (
    load_dataframe,
    state_to_attributes,
    INPUT_COLUMNS,
    ACTIONS,
)

# OPTIONAL TASK 2C [PENDING]:
# Validate the expanded dataset and verify that
# recorded features match the corrected implementation.

df = load_dataframe("data/rule_moves_v3.json")

print("Recorded games:", df["game_id"].nunique())
print("Unique seeds:", df["seed"].nunique())
print("Recorded decisions:", len(df))
print("Input features:", len(INPUT_COLUMNS))
print("Missing values:", df[INPUT_COLUMNS].isna().sum().sum())

# Validate dataset structure.
assert df["game_id"].nunique() == 50
assert df["seed"].nunique() == 50
assert len(df) == 16207
assert len(INPUT_COLUMNS) == 23
assert not df[INPUT_COLUMNS].isna().any().any()
assert df["direction"].isin(ACTIONS).all()
assert np.isfinite(df[INPUT_COLUMNS].to_numpy(dtype=float)).all()

# Prevent overlap with evaluation games.
assert not set(df["seed"]) & set(range(1000, 1010))

print("\nAction distribution:")
print(df["direction"].value_counts())

# Verify BFS and Flood Fill statistics.
print("\nBFS and Flood Fill statistics:")

for direction in ACTIONS:

    space = df[f"space_{direction}"]
    bfs = df[f"bfs_{direction}"]

    print(f"\nDirection: {direction}")
    print("Maximum reachable space:", space.max())
    print("Average reachable space:", round(space.mean(), 2))
    print("Minimum BFS distance:", bfs.min())
    print("Average BFS distance:", round(bfs.mean(), 2))
    print("Unreachable food:", (bfs == 122).sum())

    assert space.max() > 4
    assert space.between(0, 121).all()
    assert bfs.between(1, 122).all()

    # Blocked directions must have no reachable space.
    blocked = df[f"safe_{direction}"] == 0

    assert (space[blocked] == 0).all()
    assert (bfs[blocked] == 122).all()

# Recalculate features for 100 random recorded states.
print("\nVerifying recorded feature consistency...")

for _, row in df.sample(n=100, random_state=42).iterrows():

    attributes = state_to_attributes(row["state"])

    for column in INPUT_COLUMNS:
        assert row[column] == attributes[column], (
            f"Incorrect recorded attribute: {column}"
        )

print("All 100 sampled states match the current implementation.")
print("\nAll V3 validation checks passed.")