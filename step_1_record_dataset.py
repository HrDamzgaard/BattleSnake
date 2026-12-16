"""Step 1: run X complete games with the regular Battlesnake simulator.

Example: python step_1_record_dataset.py --games 10
The agent records its own state/action examples; this file only runs games
and saves the collected rows as a pandas DataFrame.
"""
import argparse
from email import parser
import logging
from pathlib import Path
import random
import subprocess
import threading

import pandas as pd
from werkzeug.serving import make_server

import main as agent
from step_0_state_attributes import load_dataframe
from server import create_app


def record_games(
        games=10,
        data="data/rule_moves.json",
        engine="battlesnake/battlesnake.exe",
        seed=100,
        seconds=120,
        mode="solo",
    ):
    
    if mode not in ("solo", "standard"):
        raise ValueError("Mode must be solo or standard")
    
    """Start the ordinary agent server, then call `battlesnake play` X times."""
    if games < 1 or seconds <= 0:
        raise ValueError("Game count and time limit must be positive.")
    engine, path = Path(engine).resolve(), Path(data)
    if not engine.is_file():
        raise FileNotFoundError(f"Battlesnake simulator not found: {engine}")
    df = load_dataframe(path) if path.exists() else pd.DataFrame()
    if len(df) and "seed" in df:
        seed = max(seed, int(df.seed.max()) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)


    move_lock = threading.Lock()
    
    def recording_move(game_state):
        with move_lock:
            return agent.move(game_state)
        
    def opponent_move(game_state):
        with move_lock:
            previous_recording = agent.recording_enabled
            
            try:
                agent.recording_enabled = False
                return agent.move(game_state)

            finally:
                agent.recording_enabled = previous_recording

    # Reuse the regular Battlesnake API server from the starter project.
    handlers = {name: getattr(agent, name) 
        for name in ("info", "start", "move", "end")}
    
    opponent_handlers = {
    "info": agent.info,
    "start": agent.start,
    "move": opponent_move,
    "end": agent.end,
    }
    
    handlers["move"] = recording_move
    
    server = make_server("127.0.0.1", 0, create_app(handlers))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    agent.recorded_rows.clear()
    agent.recording_enabled = True
    thread.start()
    
    opponent_server = None
    opponent_thread = None

    if mode == "standard":
        opponent_server = make_server(
            "127.0.0.1",
            0,
            create_app(opponent_handlers),
        )

        opponent_thread = threading.Thread(
            target=opponent_server.serve_forever,
            daemon=True,
        )

        opponent_thread.start()

    def save_dataset():
        nonlocal df
        if not agent.recorded_rows:
            return
        df = pd.concat([df, pd.DataFrame(agent.recorded_rows)], ignore_index=True)
        df = df.drop_duplicates(["game_id", "turn"], keep="last").reset_index(drop=True)
        temporary = path.with_suffix(".tmp")
        df.to_json(temporary, orient="table", index=False, indent=2)
        temporary.replace(path)
        df.drop(columns=["state"], errors="ignore").to_csv(path.with_suffix(".csv"), index=False)
        agent.recorded_rows.clear()

    try:
        for number in range(games):
            agent.recording_seed = seed + number
            random.seed(agent.recording_seed)
            print(f"Game {number + 1}/{games}, seed {agent.recording_seed}", flush=True)
            command = [str(engine), "play", "-g", "mode", "-W", "11", "-H", "11",
                       "--seed", str(agent.recording_seed), "--timeout", "500",
                       "--name", "Rule-based agent", "--url", f"http://127.0.0.1:{server.server_port}"]
            
            if mode == "standard":
                command.extend([
                    "--name", "Rule-based opponent",
                    "--url", f"http://127.0.0.1:{opponent_server.server_port}",
                ])
                
            # The game ends naturally. A timeout aborts the batch, not a fake win/loss.
            with path.with_suffix(".engine.log").open("a", encoding="utf8") as log:
                subprocess.run(command, check=True, timeout=seconds, stdout=log, stderr=log)
            save_dataset()
            print(f"Saved {len(df)} decisions to {path}", flush=True)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        
        if opponent_server is not None:
            opponent_server.shutdown()
            opponent_thread.join()
            opponent_server.server_close()
            
        agent.recording_enabled = False
        agent.recording_seed = None
        save_dataset()  # Preserve collected rows even if interrupted mid-game.
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--data", default="data/rule_moves.json")
    p.add_argument("--engine", default="battlesnake/battlesnake.exe")
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--seconds", type=float, default=120,
                   help="Maximum seconds per game before aborting")

    # OPTIONAL TASK 4C [PENDING]:
    # Allow selection of solo or multiplayer recording.
    p.add_argument(
        "--mode",
        choices=["solo", "standard"],
        default="solo",
        help="Select solo or multiplayer recording",
    )

    args = p.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    try:
        record_games(
            games=args.games,
            data=args.data,
            engine=args.engine,
            seed=args.seed,
            seconds=args.seconds,
            mode=args.mode,
        )
    except KeyboardInterrupt:
        print("Stopped. Collected examples have been saved.")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        p.exit(1, f"Recording failed: {error}. See the dataset's .engine.log file.\n")
    


if __name__ == "__main__":
    main()
