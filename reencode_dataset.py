
"""Optional Task 1E: Re-encode recorded training data."""

from pathlib import Path
import pandas as pd

from step_0_state_attributes import (
    state_to_attributes,
    load_dataframe,
    INPUT_COLUMNS,
)

# OPTIONAL TASK 1E [PENDING]:
# Recalculate features from existing game states
# without changing the original training decisions.

source = Path("data/rule_moves.json")
output = Path("data/rule_moves_v2.json")

# Prevent overwriting an existing dataset.
if output.exists():
    raise FileExistsError(f"{output} already exists.")

# Load the original 15-feature dataset.
df = pd.read_json(source, orient="table")

print("Original decisions:", len(df))

new_rows = []

# Recalculate the attributes for every recorded state.
for _, row in df.iterrows():

    # Preserve the original decision and metadata.
    example = row.to_dict()

    # Calculate all 23 input features.
    attributes = state_to_attributes(row["state"])

    # Update the training example.
    example.update(attributes)

    new_rows.append(example)

# Create the improved dataset.
new_df = pd.DataFrame(new_rows)

# Check for missing attributes.
missing = set(INPUT_COLUMNS) - set(new_df.columns)

if missing:
    raise ValueError(f"Missing attributes: {missing}")

# Save V2 without overwriting V1.
new_df.to_json(
    output,
    orient="table",
    index=False,
    indent=2
)

# Validate the new dataset.
validated = load_dataframe(output)

assert len(validated) == len(df)
assert validated["direction"].tolist() == df["direction"].tolist()
assert len(INPUT_COLUMNS) == 23
assert not validated[INPUT_COLUMNS].isna().any().any()

# Save a readable CSV version.
validated.drop(columns=["state"]).to_csv(
    output.with_suffix(".csv"),
    index=False
)

print("Recorded games:", validated["game_id"].nunique())
print("Recorded decisions:", len(validated))
print("Input features:", len(INPUT_COLUMNS))
print("Missing values:", validated[INPUT_COLUMNS].isna().sum().sum())

print("Saved:", output)
print("Dataset re-encoding completed.")
