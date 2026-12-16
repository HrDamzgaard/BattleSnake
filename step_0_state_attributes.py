"""Shared Battlesnake attributes and training examples, independent of any agent.
Edit state_to_attributes() to select recorded features and INPUT_COLUMNS to
select numeric network inputs. Recording, training and live inference all use
this schema. Other agents can import these helpers without importing a bot or
starting the simulator.
"""
import copy
from pathlib import Path

import pandas as pd

from collections import deque

ACTIONS = ["up", "down", "left", "right"]
DELTAS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}

# These numeric columns are the network's inputs. The complete apple list and
# original state are also recorded, but variable-length lists are not MLP inputs.
INPUT_COLUMNS = [
    "board_width",
    "board_height",
    "turn",
    "health",
    "snake_length",
    "head_x",
    "head_y",
    
    "safe_up",
    "safe_down",
    "safe_left",
    "safe_right",
    
    "food_dx",
    "food_dy",
    "food_distance",
    "food_count",
    
    "space_up",
    "space_down",
    "space_left",
    "space_right",
    
    "bfs_up",
    "bfs_down",
    "bfs_left",
    "bfs_right",
]

def calculate_direction_features(state, direction):
    board = state["board"]
    head = state["you"]["head"]
    
    width = board["width"]
    height = board["height"]
    
    dx, dy = DELTAS[direction]
    
    # Calc the position after taking the direction
    start = (
        head["x"] + dx,
        head["y"] + dy
    )
    
    # collect occupied body pos
    occupied = {
        (part["x"], part["y"])
        for snake in board["snakes"]
        for part in snake["body"]
    }
    
    # Collect food pos
    food = {
        (apple["x"], apple["y"]) 
        for apple in board["food"]
    }
    
    # Represent unreachable food with a large finite value
    unreachable = width * height + 1
    
    # check for wall collision
    if not (
        0 <= start[0] < width
        and 0 <= start[1] < height
    ):
        return 0, unreachable
    
    # check for body collision
    if start in occupied:
        return 0, unreachable
    
    # initialize BFS and flood fill
    queue = deque([(start, 1)])
    visited = {start}
    
    shortest_food_distance = unreachable
    
    while queue:
        
        position, distance = queue.popleft()
        x, y = position
        
        # BFS
        if position in food:
            shortest_food_distance = min(shortest_food_distance, distance)
            
        # explore neighbors tiles
        for dx, dy in DELTAS.values():
            new_x = x + dx
            new_y = y + dy
            
            new_pos = (new_x, new_y)
            
            # avoid walls
            if not (
                0 <= new_x < width
                and 0 <= new_y < height
            ):
                continue
            # avoid snake boidies
            if new_pos in occupied:
                continue
            
            # avoid revisiting
            if new_pos in visited:
                continue
            
            visited.add(new_pos)
            
            queue.append((new_pos, distance + 1))
            
    return len(visited), shortest_food_distance

def state_to_attributes(state):
    board, snake = state["board"], state["you"]
    head = snake["head"]
    
    # TODO: add further attributes you want to track. For each attribute, also add the
    #  name of the attribute in the list called INPUT_COLUMNS above.

    attributes = {
            "board_width": board["width"],
            "board_height": board["height"],
            "turn": state["turn"],
            "health": snake["health"],
            "snake_length": len(snake["body"]),
            "head_x": snake["head"]["x"],
            "head_y": snake["head"]["y"],
            }
    
    occupied = {
        (part["x"], part["y"]) 
        for s in board["snakes"]
        for part in s["body"]
    }
    
    for direction, (dx, dy) in DELTAS.items():
        new_x = head["x"] + dx
        new_y = head["y"] + dy
        
        inside_board = (
            0 <= new_x < board["width"] 
            and 
            0 <= new_y < board["height"]
        )
        
        is_safe = (
            inside_board 
            and 
            (new_x, new_y) not in occupied
        )

        attributes[f"safe_{direction}"] = int(is_safe)

    food = board["food"]
    
    attributes["food_count"] = len(food)
    
    if food:
        nearest_food = min(
            food, 
            key=lambda apple: (
                abs(apple["x"] - head["x"]) 
                + 
                abs(apple["y"] - head["y"])
            )
        )
        
        food_dx = nearest_food["x"] - head["x"]
        food_dy = nearest_food["y"] - head["y"]
        
        attributes["food_dx"] = food_dx
        attributes["food_dy"] = food_dy
        attributes["food_distance"] = (abs(food_dx) + abs(food_dy))
        
    else:
        attributes["food_dx"] = 0
        attributes["food_dy"] = 0
        attributes["food_distance"] = 0
        
    # TODO: add the following two code lines at the bottom of the action selection, function of your rule-based agent right before it returns the next_move of your snake.
    #       if recording_enabled:
    #           record_state(game_state, next_move)
    
    for direction in ACTIONS:

        space, food_distance = calculate_direction_features(
            state, direction
        )

        # Flood Fill: Number of reachable tiles.
        attributes[f"space_{direction}"] = space

        # BFS: Shortest distance to food.
        attributes[f"bfs_{direction}"] = food_distance

    return attributes


def make_training_example(game_state, direction, *, label_source, seed=None):
    """Build an independent state/action snapshot for any agent's dataset.

    The caller owns the rows and decides when to store them. For example:
    rows.append(make_training_example(state, direction, label_source="my_agent"))
    """
    row = {
        **state_to_attributes(game_state),
        "game_id": game_state["game"]["id"],
        "turn": game_state["turn"],
        "seed": seed,
        "direction": direction,
        "label_source": label_source,
        "state": game_state,
    }
    return copy.deepcopy(row)


def load_dataframe(path):
    """Restore the saved pandas DataFrame, including its nested apple lists."""
    df = pd.read_json(Path(path), orient="table")
    required = set(INPUT_COLUMNS + ["game_id", "turn", "direction", "state"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Record a new dataset after changing attributes.")
    if df.empty:
        raise ValueError("The DataFrame is empty. Record some agent decisions in Step 1 first.")
    if not df["direction"].isin(ACTIONS).all():
        raise ValueError("Every label must be up, down, left or right.")
    if df.duplicated(["game_id", "turn"]).any():
        raise ValueError("The dataset contains duplicate game/turn pairs.")
    return df
