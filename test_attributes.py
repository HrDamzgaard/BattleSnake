import json
from pathlib import Path
from step_0_state_attributes import (
    state_to_attributes,
    INPUT_COLUMNS,
)

state = json.loads(
    Path("sample_move.json").read_text()
)

attributes = state_to_attributes(state)

for name in INPUT_COLUMNS:
    print(f"{name}: {attributes[name]}")

vector = [attributes[name] for name in INPUT_COLUMNS]

print("Input vector:", vector)
print("Number of inputs:", len(vector))
print("Missing attributes:", set(INPUT_COLUMNS) - attributes.keys())

#######

from step_0_state_attributes import calculate_direction_features

test_state = {
    "board": {
        "width": 11,
        "height": 11,
        "food": [
            {"x": 8, "y": 5}
        ],
        "snakes": [
            {
                "body": [
                    {"x": 5, "y": 5},
                    {"x": 4, "y": 5},
                    {"x": 3, "y": 5}
                ]
            }
        ]
    },
    "you": {
        "head": {"x": 5, "y": 5}
    }
}

print("\nCorrected BFS and Flood Fill test:")

for direction in ["up", "down", "left", "right"]:
    space, distance = calculate_direction_features(
        test_state, direction
    )

    print(f"{direction}: space={space}, bfs={distance}")

assert calculate_direction_features(test_state, "up") == (118, 5)
assert calculate_direction_features(test_state, "down") == (118, 5)
assert calculate_direction_features(test_state, "left") == (0, 122)
assert calculate_direction_features(test_state, "right") == (118, 3)


print("All BFS and Flood Fill tests passed.")