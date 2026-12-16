
"""Step 5: Evaluate MLP, CNN, rule-based and prediction-aware
agents against the rule-based agent in multiplayer competition."""

import argparse
import json
import logging
from pathlib import Path
import random
import subprocess
import threading

import pandas as pd
from werkzeug.serving import make_server

import main as rule_based_agent

from step_3_neural_agent import NeuralAgent, create_app
from step_3_cnn_neural_agent import CNNAgent

rule_agent_lock = threading.Lock()


def configured_rule_callback(callback, prediction_enabled):

    def wrapped(state):

        with rule_agent_lock:

            previous_flag = (
                rule_based_agent.opponent_prediction_enabled
            )

            try:

                rule_based_agent.opponent_prediction_enabled = (
                    prediction_enabled
                )

                return callback(state)

            finally:

                rule_based_agent.opponent_prediction_enabled = (
                    previous_flag
                )

    return wrapped

def game_result(game, seed, starts, ends):

    if not all(
        name in starts and name in ends
        for name in ("Neural", "Rule-based")
    ):
        raise RuntimeError("Missing game start or end information")

    neural_id = starts["Neural"]["you"]["id"]
    rule_id = starts["Rule-based"]["you"]["id"]

    # Use the latest available end state.
    final_state = max(
        ends.values(),
        key=lambda state: state["turn"],
    )

    surviving_ids = {
        snake["id"]
        for snake in final_state["board"]["snakes"]
    }

    neural_alive = neural_id in surviving_ids
    rule_alive = rule_id in surviving_ids

    # Determine the winner.
    if neural_alive and not rule_alive:
        winner = "Neural"

    elif rule_alive and not neural_alive:
        winner = "Rule-based"

    elif not neural_alive and not rule_alive:
        winner = "Draw"

    else:
        winner = "Undetermined"

    neural_points = (
        ends["Neural"]["you"]["length"]
        - starts["Neural"]["you"]["length"]
    )

    rule_points = (
        ends["Rule-based"]["you"]["length"]
        - starts["Rule-based"]["you"]["length"]
    )

    return {
        "Game": game,
        "Seed": seed,
        "Winner": winner,
        "Points Neural": neural_points,
        "Points Rule-based": rule_points,
        "Game turns": final_state["turn"],
    }


# TODO OPT5A [PENDING]: Support MLP and CNN evaluation.
def evaluate(
    model="models/rb_trained_nn_model_v4.pt",
    games=10,
    engine="battlesnake/battlesnake.exe",
    seed_start=1000,
    seconds=120,
    agent_type="mlp",
):

    if games < 1 or seconds <= 0:
        raise ValueError(
            "Game count and time limit must be positive."
        )

    engine = Path(engine).resolve()

    if not engine.is_file():
        raise FileNotFoundError(
            f"Battlesnake simulator not found: {engine}"
        )


    used_seeds = []

    if agent_type in ("mlp", "cnn"):

        metadata = Path(model).with_suffix(".json")

        if metadata.exists():

            used_seeds = json.loads(
                metadata.read_text(encoding="utf8")
            )["recorded_seeds"]

    elif agent_type in ("rule", "prediction"):

        with Path("data/rule_moves_v5.json").open(
            encoding="utf-8"
        ) as f:

            recordings = json.load(f)["data"]

        used_seeds = [
            row["seed"]
            for row in recordings
        ]

    requested_seeds = set(
        range(seed_start, seed_start + games)
    )

    if set(used_seeds) & requested_seeds:

        raise ValueError(
            "Choose --seed-start outside the recorded training seeds."
        )

    neural_start = None
    neural_end = None
    neural_info = None

    if agent_type == "mlp":

        neural = NeuralAgent(model)
        neural_move = neural.move

    elif agent_type == "cnn":

        neural = CNNAgent(model)
        neural_move = neural.cnn_move

    # OPT6I.3 [DONE]: Original and enhanced rule-based agents.
    elif agent_type in ("rule", "prediction"):

        prediction_enabled = (
            agent_type == "prediction"
        )

        neural_move = configured_rule_callback(
            rule_based_agent.move,
            prediction_enabled
        )

        neural_start = configured_rule_callback(
            rule_based_agent.start,
            prediction_enabled
        )

        neural_end = configured_rule_callback(
            rule_based_agent.end,
            prediction_enabled
        )

        neural_info = rule_based_agent.info

        # Warm up before starting the HTTP servers.
        if prediction_enabled:

            with Path("data/rule_moves_v5.json").open(
                encoding="utf-8"
            ) as f:

                warmup_state = json.load(f)["data"][0]["state"]

            neural_start(warmup_state)

            if rule_based_agent.opponent_prediction_model is None:
                raise RuntimeError(
                    "Opponent prediction model failed to load."
                )

            model = str(
                rule_based_agent.OPPONENT_MODEL_PATH
            )

        else:

            model = "No neural model"

    else:

        raise ValueError(
            f"Unknown agent type: {agent_type}"
        )

    print("Agent type:", agent_type.upper())
    print("Model:", model)

    starts, ends, results = {}, {}, []

    def scored_app(name, move, start=None, end=None, info=None):

        def on_start(state):

            starts[name] = state

            if start:
                start(state)

        def on_end(state):

            ends[name] = state

            if end:
                end(state)

        return create_app(
            move,
            start=on_start,
            end=on_end,
            info=info,
        )

    # Use the selected neural movement function.
    apps = [
        scored_app(
            "Neural",
            neural_move,
            start=neural_start,
            end=neural_end,
            info=neural_info,
        ),

        scored_app(
            "Rule-based",

            configured_rule_callback(
                rule_based_agent.move,
                False
            ),

            start=configured_rule_callback(
                rule_based_agent.start,
                False
            ),

            end=configured_rule_callback(
                rule_based_agent.end,
                False
            ),

            info=rule_based_agent.info,
        ),
    ]

    # 2. Start one server thread for each agent.
    # Port 0 chooses a free local port.
    servers, threads = [], []

    try:

        for app in apps:

            server = make_server(
                "127.0.0.1",
                0,
                app,
            )

            thread = threading.Thread(
                target=server.serve_forever,
                daemon=True,
            )

            thread.start()

            servers.append(server)
            threads.append(thread)

        # 3. Each seed is played once in a direct multiplayer game.
        for game in range(games):

            starts.clear()
            ends.clear()

            seed = seed_start + game

            random.seed(seed)

            print(
                f"Game {game + 1}/{games}, seed {seed}: "
                f"{agent_type.upper()} vs Rule-based",
                flush=True,
            )

            command = [
                str(engine),
                "play",
                "-g", "standard",
                "-W", "11",
                "-H", "11",
                "--seed", str(seed),
                "--timeout", "500",

                # Neural agent.
                "--name", "Neural",
                "--url",
                f"http://127.0.0.1:{servers[0].server_port}",

                # Rule-based agent.
                "--name", "Rule-based",
                "--url",
                f"http://127.0.0.1:{servers[1].server_port}",
            ]

            subprocess.run(
                command,
                check=True,
                timeout=seconds,
            )

            results.append(
                game_result(
                    game + 1,
                    seed,
                    starts,
                    ends,
                )
            )

    finally:

        for server in servers:
            server.shutdown()
            server.server_close()

        for thread in threads:
            thread.join()

    table = pd.DataFrame(results)

    print(
        f"\n{agent_type.upper()} vs Rule-based "
        "- Direct competition"
    )

    print(table.to_string(index=False))

    neural_wins = (
        table["Winner"] == "Neural"
    ).sum()

    rule_wins = (
        table["Winner"] == "Rule-based"
    ).sum()

    draws = (
        table["Winner"] == "Draw"
    ).sum()

    undetermined = (
        table["Winner"] == "Undetermined"
    ).sum()

    print("\nCompetition summary:")

    print("Agent type:", agent_type.upper())
    print("Model:", model)
    print("Games:", len(table))
    print("Neural wins:", neural_wins)
    print("Rule-based wins:", rule_wins)
    print("Draws:", draws)
    print("Undetermined:", undetermined)

    print(
        f"Neural win rate: "
        f"{neural_wins / len(table):.1%}"
    )

    print(
        f"Rule-based win rate: "
        f"{rule_wins / len(table):.1%}"
    )

    print(
        f"Average game duration: "
        f"{table['Game turns'].mean():.1f}"
    )

    print(
        f"Average neural points: "
        f"{table['Points Neural'].mean():.1f}"
    )

    print(
        f"Average rule-based points: "
        f"{table['Points Rule-based'].mean():.1f}"
    )

    return table


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--model",
        default="models/rb_trained_nn_model_v4.pt",
    )

    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Number of direct multiplayer games",
    )

    parser.add_argument(
        "--engine",
        default="battlesnake/battlesnake.exe",
    )

    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=120,
    )

    # TODO OPT5A [PENDING]:
    # Select neural network architecture.
    parser.add_argument(
        "--agent-type",
        choices=[
            "mlp",
            "cnn",
            "rule",
            "prediction"
        ],
        default="mlp",
        help="Select the evaluated agent.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save competition results as CSV.",
    )

    args = parser.parse_args()

    logging.getLogger("werkzeug").setLevel(
        logging.ERROR
    )

    table = evaluate(
        args.model,
        args.games,
        args.engine,
        args.seed_start,
        args.seconds,
        agent_type=args.agent_type,
    )

    if args.output is not None:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        table.to_csv(
            args.output,
            index=False,
        )

        print(f"Saved {args.output}")
