"""Tasks: implement a one-step Q update, then connect the agent/environment loop.

The supplied runner creates a zero-initialized Q-table and manages episodes,
epsilon decay, logging, plots, checkpoint files and videos. You implement learning.
No labelled actions, neural network or pre-trained policy is provided.
"""
import numpy as np
from step_1_q_state import encode_state
from step_2_q_choose_action import choose_action


def update_q(q, state, action, reward, next_state,
             terminated, alpha, gamma):

    target = reward

    if not terminated:
        target += gamma * np.max(q[next_state])

    td_error = target - q[state][action]

    q[state][action] += alpha * td_error


def train_episode(env, q, epsilon, rng, seed, alpha, gamma, encoder=encode_state):

    observation, _ = env.reset(seed=seed)

    state = encoder(observation)

    episode_reward = 0.0
    steps = 0

    while True:

        action = choose_action(
            q[state], epsilon, rng
        )

        next_observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        next_state = None

        if not terminated:
            next_state = encoder(next_observation)

        update_q(
            q,
            state,
            action,
            reward,
            next_state,
            terminated,
            alpha,
            gamma
        )

        episode_reward += reward
        steps += 1

        if terminated or truncated:
            break

        state = next_state

    return dict(
        reward=episode_reward,
        steps=steps,
        apples=info['apples'],
        terminated=terminated,
        truncated=truncated,
        reason=info['reason']
    )

if __name__ == '__main__':
    from supplied_experiment import train_cli
    train_cli(encode_state, choose_action, train_episode)
