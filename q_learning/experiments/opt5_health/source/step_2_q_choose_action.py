import numpy as np


def choose_action(q_values, epsilon, rng):

    if rng.random() < epsilon:
        return int(rng.integers(0, 4))

    max_q = np.max(q_values)

    best_actions = np.flatnonzero(q_values == max_q)
    
    return int(rng.choice(best_actions))

if __name__ == '__main__':
    values = np.array([0., 2., -1., 2.])
    for epsilon in [1., 0.]:
        rng = np.random.default_rng(5)
        counts = np.bincount([choose_action(values, epsilon, rng) for _ in range(1000)], minlength=4)
        print(f'epsilon={epsilon}: counts for up/down/left/right = {counts}')
    print('Explain how these counts reflect exploration and exploitation.')
