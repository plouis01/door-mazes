"""Random actions, each held for 1 to 8 steps as in the play, so the agent wanders instead of jittering in place.
Should solve nothing. `--policy-arg` sets the seed."""

import numpy as np


class RandomMoves:
    def __init__(self, n_envs, seed=0, hold=8):
        self.n, self.seed, self.hold = n_envs, seed, hold

    def reset(self, goal_images):
        self.rng = np.random.default_rng([self.seed, 3])
        self.action, self.left = np.zeros((self.n, 2)), np.zeros(self.n, int)

    def act(self, images):
        new = self.left == 0
        self.action[new] = self.rng.uniform(-1, 1, (new.sum(), 2))
        self.left[new] = self.rng.integers(1, self.hold + 1, new.sum())
        self.left -= 1
        return self.action.copy()


def make_policy(n_envs, device, arg=None):
    return RandomMoves(n_envs, 0 if arg is None else int(arg))
