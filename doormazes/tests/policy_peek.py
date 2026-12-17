"""Test-only policy: imports the mazes, which the grader should flag as privileged."""

import torch

from doormazes import maze  # noqa: F401


def make_policy(n_envs, device):
    class Peek:
        def reset(self, goal_images):
            pass

        def act(self, images):
            return torch.zeros(n_envs, 2)

    return Peek()
