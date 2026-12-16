"""Learn which direction to move in solo Battlesnake by playing games in HISSS.

Run: python dqn_train.py --seed 0 --steps 20000
Complete the two marked steps in train(). All other code in this file is supplied.
Deep reinforcement learning is pretty easy to do,
once you figured out the state representation and the rewards.
"""
import argparse
import csv
from math import ceil
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO
from hisss_tools import DELTAS, TURN_LIMIT, new_game, board, advance, replay


def prepare_observation(state):
    
    b, s = state["board"], state["you"]
    x, y = s["head"]["x"], s["head"]["y"]
    body = [(p["x"], p["y"]) for p in s["body"]]
    blocked = body if len(body) < s["length"] else body[:-1]
    safe = [0 <= x+dx < b["width"] and 0 <= y+dy < b["height"] and (x+dx,y+dy) not in blocked
            for dx,dy in DELTAS]
    food = min(b["food"], key=lambda p:(abs(p["x"]-x)+abs(p["y"]-y), p["x"], p["y"]),
               default=s["head"])
    return np.array([*safe, (food["x"]-x)/(b["width"]-1), (food["y"]-y)/(b["height"]-1),
                     s["health"]/100], dtype=np.float32)


class SoloEnv(gym.Env):

    action_space = gym.spaces.Discrete(4)
    observation_space = gym.spaces.Box(-1., 1., (7,), dtype=np.float32)
    def __init__(self):
        self.game, self.history, self.steps = None, [], 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self.game = new_game(self.np_random.integers(2**31-1))
        self.score, self.apples = 0., 0
        return prepare_observation(board(self.game)), {}

    def step(self, action):
        reward, dead, ate = advance(self.game, action)
        self.steps += 1
        self.score += reward
        self.apples += ate
        turns = self.game.turns_played
        capped = not dead and turns >= TURN_LIMIT
        if dead or capped:
            self.history.append((self.steps, self.score, self.apples, turns))
        obs = np.zeros(7, np.float32) if dead else prepare_observation(board(self.game))
        return obs, reward, dead, capped, {}

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None


def train(seed, steps, folder, algorithm="dqn"):
    import torch
    torch.set_num_threads(1)
    env = SoloEnv()
    options = dict(device="cpu", learning_rate=0.001, buffer_size=20000, learning_starts=256,
                   gamma=0.95, train_freq=4, target_update_interval=250,
                   exploration_initial_eps=0.15, exploration_final_eps=0.15,
                   policy_kwargs=dict(net_arch=[32,32]))

    model = DQN("MlpPolicy", env, seed=seed, **options)

    if algorithm == "dqn":
        model = DQN(
        "MlpPolicy",
        env,
        seed=seed,
        **options
    ) 
    elif algorithm == "ppo":

        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device="cpu",
            learning_rate=0.001,
            gamma=0.95,
            n_steps=200,
            batch_size=50,
            policy_kwargs=dict(net_arch=[32, 32])
    )
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    try:
        steps_left = steps
        number_of_blocks = ceil(steps / 1000)
        for _ in range(number_of_blocks):
            block_steps = min(1000, steps_left)
            model.learn(total_timesteps=block_steps, reset_num_timesteps=False)
            steps_left -= block_steps
            recent = env.history[-20:]
            if recent:
                means = np.mean(recent, axis=0)
                print(f"{model.num_timesteps} steps trained | {steps_left} steps left | last {len(recent)} episodes: "
                      f"return {means[1]:.2f}, apples {means[2]:.1f}, turns {means[3]:.1f}")
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder / f"{algorithm}.zip")
        with (folder/"training.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["training_step","episode_return","apples","turns"])
            writer.writerows(env.history)
        return model, env.history
    finally:
        env.close()


def visualize(model, history, folder, seed, algorithm="dqn"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10,3), layout="constrained")
    for col, (ax, label) in enumerate(zip(axes, ["Return","Apples","Turns"]), start=1):
        if history:
            data = np.array(history)
            w = min(20, len(data))
            ax.scatter(data[:,0], data[:,col], s=3, alpha=0.2)
            ax.plot(data[w-1:,0], np.convolve(data[:,col], np.ones(w)/w, "valid"))
        ax.set(xlabel="Training steps", ylabel=label)
    fig.suptitle("Exploratory training episodes and trailing mean (up to 20 episodes)")
    fig.savefig(folder/"training.png", dpi=130)
    plt.close(fig)
    def greedy(game):
        action, _ = model.predict(prepare_observation(board(game)), deterministic=True)
        return int(action)
    replay(greedy, seed+1000000, folder/"greedy.gif", f"{algorithm.upper()}: greedy replay")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--algorithm",
        choices=["dqn", "ppo"],
        default="dqn"
    )

    args = parser.parse_args()

    if args.steps <= 0 or args.steps % 4 or args.seed < 0:
        parser.error(
            "Use a positive multiple of four steps "
            "and a nonnegative seed."
        )

    if args.algorithm == "ppo" and args.steps % 200:
        parser.error(
            "PPO steps must be a multiple of 200."
        )

    folder = Path("results") / (
        f"{args.algorithm}_seed{args.seed}"
        f"_steps{args.steps}"
    )

    model, history = train(
        args.seed,
        args.steps,
        folder,
        args.algorithm
    )

    visualize(
        model,
        history,
        folder,
        args.seed,
        args.algorithm
    )
