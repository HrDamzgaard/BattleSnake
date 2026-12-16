# Welcome to
# __________         __    __  .__                               __
# \______   \_____ _/  |__/  |_|  |   ____   ______ ____ _____  |  | __ ____
#  |    |  _/\__  \\   __\   __\  | _/ __ \ /  ___//    \\__  \ |  |/ // __ \
#  |    |   \ / __ \|  |  |  | |  |_\  ___/ \___ \|   |  \/ __ \|    <\  ___/
#  |________/(______/__|  |__| |____/\_____>______>___|__(______/__|__\\_____>
#
# This file can be a nice home for your Battlesnake logic and helper functions.
#
# To get you started we've included code to prevent your Battlesnake from moving backwards.
# For more info see docs.battlesnake.com

import random
import typing
from collections import deque

directions = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}


# info is called when you create your Battlesnake on play.battlesnake.com
# and controls your Battlesnake's appearance
# TIP: If you open your Battlesnake URL in a browser you should see this data
def info() -> typing.Dict:
    print("INFO")

    return {
        "apiversion": "1",
        "author": "",  # TODO: Your Battlesnake Username
        "color": "#888888",  # TODO: Choose color
        "head": "default",  # TODO: Choose head
        "tail": "default",  # TODO: Choose tail
    }


# start is called when your Battlesnake begins a game
def start(game_state: typing.Dict):
    print("GAME START")


# end is called when your Battlesnake finishes a game
def end(game_state: typing.Dict):
    print("GAME OVER\n")
    
def manhattan_distance(position1, position2):
    return (
        abs(position1["x"] - position2["x"])
        + abs(position1["y"] - position2["y"])
    )
    
def find_path_to_food(game_state, safe_moves):
    board = game_state["board"]
    head = game_state["you"]["body"][0]
    
    width = board["width"]
    height = board["height"]
    
    food = {(apple["x"], apple["y"]) for apple in board["food"]}
    
    occupied = {(part["x"], part["y"]) for snake in board["snakes"] for part in snake["body"]}
    
    queue = deque()
    visited = {(head["x"], head["y"])}
    
    # Start with the moves taht are already safe
    for direction in safe_moves:
        dx, dy = directions[direction]

        x = head["x"] + dx
        y = head["y"] + dy

        queue.append((x, y, direction))
        visited.add((x, y))

    # Explore the board
    while queue:
        x, y, first_move = queue.popleft()

        # Have we found food?
        if (x, y) in food:
            return first_move

        # Explore neighboring squares
        for dx, dy in directions.values():
            new_x = x + dx
            new_y = y + dy

            position = (new_x, new_y)

            # Check board boundaries
            if not (0 <= new_x < width and
                    0 <= new_y < height):
                continue

            # Check for snake bodies
            if position in occupied:
                continue

            # Check if already explored
            if position in visited:
                continue

            visited.add(position)

            queue.append(
                (new_x, new_y, first_move)
            )

    # No reachable food found
    return None

def get_food_distances(game_state, snake, allowed_moves=None):
    board = game_state["board"]
    width = board["width"]
    height = board["height"]
    
    head = snake["body"][0]
    start = (head["x"], head["y"])
    
    food = {
        (apple["x"], apple["y"]) 
        for apple in board["food"]
    }
    
    occupied = {
        (part["x"], part["y"])
        for s in board["snakes"]
        for part in s["body"]
    }

    queue = deque([(start, 0, None)])
    visited = {start}
    food_distances = {}

    while queue:
        position, distance, first_move = queue.popleft()
        x, y = position

        # Record the distance and first move to food
        if position in food:
            food_distances[position] = (distance, first_move)

        for direction, (dx, dy) in directions.items():

            # Respect the safe moves on the first step
            if distance == 0 and allowed_moves is not None:
                if direction not in allowed_moves:
                    continue

            new_x = x + dx
            new_y = y + dy
            new_position = (new_x, new_y)

            # Check walls
            if not (0 <= new_x < width and
                    0 <= new_y < height):
                continue

            # Check snake bodies
            if new_position in occupied:
                continue

            # Avoid revisiting positions
            if new_position in visited:
                continue

            visited.add(new_position)

            queue.append((
                new_position,
                distance + 1,
                direction if first_move is None else first_move
            ))

    return food_distances

def find_competitive_food(game_state, safe_moves):
    my_snake = game_state["you"]
    my_length = len(my_snake["body"])

    # Calculate our distance to every reachable apple
    my_distances = get_food_distances(
        game_state, my_snake, safe_moves
    )

    opponent_distances = []

    # Calculate distances for every opponent
    for snake in game_state["board"]["snakes"]:

        if snake["id"] == my_snake["id"]:
            continue

        distances = get_food_distances(
            game_state, snake
        )

        opponent_distances.append((
            len(snake["body"]),
            distances
        ))

    best_distance = float("inf")
    best_move = None

    # Evaluate every apple we can reach
    for apple, (my_distance, first_move) in my_distances.items():

        can_reach_first = True

        for opponent_length, distances in opponent_distances:

            enemy_distance = distances.get(
                apple, (float("inf"), None)
            )[0]

            # Opponent can reach the apple before us
            if enemy_distance < my_distance:
                can_reach_first = False
                break

            # Opponent arrives simultaneously and is dangerous
            if (enemy_distance == my_distance and
                    opponent_length >= my_length):
                can_reach_first = False
                break

        # Choose the closest favorable apple
        if can_reach_first and my_distance < best_distance:
            best_distance = my_distance
            best_move = first_move

    return best_move

def flood_fill(game_state, start_position):
    board = game_state["board"]

    width = board["width"]
    height = board["height"]

    occupied = {
        (part["x"], part["y"])
        for snake in board["snakes"]
        for part in snake["body"]
    }

    queue = deque([start_position])
    visited = {start_position}

    while queue:
        x, y = queue.popleft()

        for dx, dy in directions.values():
            new_x = x + dx
            new_y = y + dy

            position = (new_x, new_y)

            # Check board boundaries
            if not (0 <= new_x < width and
                    0 <= new_y < height):
                continue

            # Check for occupied positions
            if position in occupied:
                continue

            # Check if already visited
            if position in visited:
                continue

            visited.add(position)
            queue.append(position)

    return len(visited)
    

    # move is called on every turn and returns your next move
    # Valid moves are "up", "down", "left", or "right"
    # See https://docs.battlesnake.com/api/example-move for available data
def move(game_state: typing.Dict) -> typing.Dict:

    is_move_safe = {"up": True, "down": True, "left": True, "right": True}

    # We've included code to prevent your Battlesnake from moving backwards
    my_head = game_state["you"]["body"][0]  # Coordinates of your head
    my_neck = game_state["you"]["body"][1]  # Coordinates of your "neck"

    if my_neck["x"] < my_head["x"]:  # Neck is left of head, don't move left
        is_move_safe["left"] = False

    elif my_neck["x"] > my_head["x"]:  # Neck is right of head, don't move right
        is_move_safe["right"] = False

    elif my_neck["y"] < my_head["y"]:  # Neck is below head, don't move down
        is_move_safe["down"] = False

    elif my_neck["y"] > my_head["y"]:  # Neck is above head, don't move up
        is_move_safe["up"] = False

    # TODO: Step 1 - Prevent your Battlesnake from moving out of bounds
    board_width = game_state['board']['width']
    board_height = game_state['board']['height']
    
    if my_head['x'] == 0:
        is_move_safe['left'] = False
    
    if my_head['x'] == board_width - 1:
        is_move_safe['right'] = False
    
    if my_head['y'] == 0:
        is_move_safe['down'] = False
        
    if my_head['y'] == board_height - 1:    
        is_move_safe['up'] = False

    # TODO: Step 2 - Prevent your Battlesnake from colliding with itself
    my_body = game_state["you"]["body"]

    for part in my_body:
        if part["x"] == my_head["x"] - 1 and part["y"] == my_head["y"]:
            is_move_safe["left"] = False

        if part["x"] == my_head["x"] + 1 and part["y"] == my_head["y"]:
            is_move_safe["right"] = False

        if part["x"] == my_head["x"] and part["y"] == my_head["y"] - 1:
            is_move_safe["down"] = False

        if part["x"] == my_head["x"] and part["y"] == my_head["y"] + 1:
            is_move_safe["up"] = False

    # TODO: Step 3 - Prevent your Battlesnake from colliding with other Battlesnakes
    opponents = game_state["board"]["snakes"]

    for snake in opponents:
        if snake["id"] == game_state["you"]["id"]:
            continue

        for part in snake["body"]:
            if part["x"] == my_head["x"] - 1 and part["y"] == my_head["y"]:
                is_move_safe["left"] = False

            if part["x"] == my_head["x"] + 1 and part["y"] == my_head["y"]:
                is_move_safe["right"] = False

            if part["x"] == my_head["x"] and part["y"] == my_head["y"] - 1:
                is_move_safe["down"] = False

            if part["x"] == my_head["x"] and part["y"] == my_head["y"] + 1:
                is_move_safe["up"] = False

    #task 6 - Reduce possible collision with positions where opponents may walk in the next time step (except you have the power to kill them)
    previously_safe_moves = is_move_safe.copy()
    my_length = len(my_body)
    
    dangerous_positions = set()
    
    for snake in opponents:
        # skip our own snake
        if snake["id"] == game_state["you"]["id"]:
            continue
        
        opponent_length = len(snake["body"])
        
        # ignore shorter opponents
        if opponent_length < my_length:
            continue
        
        opponent_head = snake["body"][0]
        
        # predict possible opponent movements
        for dx, dy in directions.values():
            enemy_x = opponent_head["x"] + dx
            enemy_y = opponent_head["y"] + dy
            
            if (0 <= enemy_x < board_width and 0 <= enemy_y < board_height):
                dangerous_positions.add((enemy_x, enemy_y))
                                        
        # check our own possible movements
        for direction, (dx, dy) in directions.items():
            new_x = my_head["x"] + dx
            new_y = my_head["y"] + dy
            
            if (new_x, new_y) in dangerous_positions:
                is_move_safe[direction] = False
    
    # if all moves became unsafe due to head to head risk, restore the OG safe moves.
    if not any(is_move_safe.values()):
        is_move_safe = previously_safe_moves.copy()
    
    # Are there any safe moves left?
    safe_moves = []
    for move, isSafe in is_move_safe.items():
        if isSafe:
            safe_moves.append(move)

    if len(safe_moves) == 0:
        print(f"MOVE {game_state['turn']}: No safe moves detected! Moving down")
        return {"move": "down"}
    
    #for debugging purposes, print out the head, body, and safe moves
    """
    print("Head:", my_head)
    print("Body:", my_body)
    print("Move safety:", is_move_safe)
    print("Safe moves:", safe_moves)
    """

    # Step 4 - Move towards the nearest food
    food = game_state["board"]["food"]

    #Task 4: Gather the nearest food
    """# Default to a random safe move
    next_move = random.choice(safe_moves)

    if food:
        nearest_food = min(
            food,
            key=lambda apple: manhattan_distance(my_head, apple)
        )

        best_distance = float("inf")

        for direction in safe_moves:
            dx, dy = directions[direction]

            new_head = {
                "x": my_head["x"] + dx,
                "y": my_head["y"] + dy,
            }

            distance = manhattan_distance(new_head, nearest_food)

            if distance < best_distance:
                best_distance = distance
                next_move = direction """
    """
    #Task 5: implemennt a pathfinder to gather as many apples as fast as possible (BFS)
    next_move = find_path_to_food(game_state, safe_moves)
    # If no food is reachable, choose a random safe move
    if next_move is None:
        next_move = random.choice(safe_moves)
    """    
    #Task 7 - Determine all positions that are reachable
    move_spaces = {}

    for direction in safe_moves:
        dx, dy = directions[direction]

        new_position = (
            my_head["x"] + dx,
            my_head["y"] + dy
        )

        move_spaces[direction] = flood_fill(
            game_state, new_position
        )

    # Prefer moves with enough space for our snake
    spacious_moves = [
        direction
        for direction in safe_moves
        
            
        if move_spaces[direction] >= len(my_body) * 1.5
    ]
    """                                             ^^^
    1.0 More agressive food collection
    1.25 sligthly more cautious
    1.5 more conservative space requirements
    2.0 strong preference for open areas
    """

    # If there is not enough space, choose the largest area
    if not spacious_moves:
        max_space = max(move_spaces.values())

        spacious_moves = [
            direction
            for direction in safe_moves
            if move_spaces[direction] == max_space
        ]
    
    # Task 8 - Determine which apples can be reached by opponents faster than you could reach them
    next_move = find_competitive_food(game_state, spacious_moves)
    
    # Task 5 - Find food using the remaining moves
    if next_move is None:
        next_move = find_path_to_food(game_state, spacious_moves)

    # If no food is reachable, prefer the largest area
    if next_move is None:
        next_move = max(spacious_moves, key=lambda direction: move_spaces[direction]) 
    
    print(f"MOVE {game_state['turn']}: {next_move}")
    return {"move": next_move}


# Start server when `python main.py` is run
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})
