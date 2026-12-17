"""Test-only policy: plays the actions in an .npy file of shape (steps, B, 2), one step after the other, whatever it
sees. With actions recorded from the solver, the grader has to solve every task in exactly 60 steps."""

import numpy as np


class Replay:
    def __init__(self, path):
        self.actions = np.load(path)

    def reset(self, goal_images):
        self.t = 0

    def act(self, images):
        self.t += 1
        return self.actions[min(self.t, len(self.actions)) - 1]


def make_policy(n_envs, device, arg):
    return Replay(arg)
