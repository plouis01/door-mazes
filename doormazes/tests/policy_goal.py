"""Test-only policy: writes the goal images and the first images that it gets into the .npz file named by its
argument, and never moves."""

import numpy as np
import torch


class Keep:
    def __init__(self, n, path):
        self.n, self.path = n, path

    def reset(self, goal_images):
        self.goal = goal_images.numpy()

    def act(self, images):
        np.savez(self.path, goal=self.goal, first=images.numpy())
        return torch.zeros(self.n, 2)


def make_policy(n_envs, device, arg):
    return Keep(n_envs, arg)
