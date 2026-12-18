"""LeWM's planner, as a policy for the grader. It plans with the same world models as `search.py`.

It is the cross-entropy method. It draws sequences of actions at random, imagines where each one leads, and draws the
next ones around those that end most like the goal. How much alike two images are is the squared distance between their
latent states. This is how LeWM's evaluation plans: the `CEMSolver` and the `WorldModelPolicy` of stable-worldmodel
0.0.5, with the settings of LeWM's `config/eval`, which are the same for all of its worlds.

    python -m doormazes.grade --policy doormazes.baselines.cem --policy-arg B --level none \\
        --step-timeout 3600 --trained-on "play 400k" --planner "LeWM's: cross-entropy method, distance of latent states"

`--policy-arg` is as in `search.py`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .search import Mind, PlanPolicy, recall
from .world import STRIDE

# The mean of the actions in the play, and their standard deviation. LeWM draws its sequences in units of its data.
MEAN, UNIT = (0.0011, 0.0003), (0.5778, 0.5770)


class CEM:
    """LeWM's planner, as described at the top. It plays a whole plan before it makes the next one.

    Args:
        mind: What it imagines with.
        horizon: How many steps ahead it plans, with another action at every step.
        samples: Sequences per round.
        elites: How many of them the next round is drawn around.
        rounds: Rounds per plan.
        together: Tasks to plan for at a time. LeWM takes one at a time, which is slower.
        seed: Draws the sequences.
    """

    def __init__(
        self,
        mind: Mind,
        horizon: int = 25,
        samples: int = 300,
        elites: int = 30,
        rounds: int = 30,
        together: int = 10,
        seed: int = 0,
    ):
        self.mind, self.replan, self.samples, self.elites, self.rounds = mind, horizon, samples, elites, rounds
        self.together, self.seed = together, seed

    def start(self, goal_images: Tensor) -> None:
        self.mind.start(goal_images, self.together)
        self.rng = torch.Generator().manual_seed(self.seed)  # On the CPU, so that every device gets the same sequences.

    def search(self, tasks: Tensor, states: Tensor) -> Tensor:
        """(N,) tasks and their states now -> (N, replan, 2) the actions to play next."""
        device, shape = states.device, (len(tasks), self.samples, self.replan, 2)
        middle, unit = (torch.tensor(x, device=device) for x in (MEAN, UNIT))
        first, goals = (x.repeat_interleave(self.samples, 0) for x in (states, self.mind.goals[tasks]))
        each = torch.arange(len(tasks), device=device)[:, None]
        mean, spread = torch.zeros(shape, device=device)[:, :1], 1.0
        for _ in range(self.rounds):
            plans = mean + spread * torch.randn(shape, generator=self.rng).to(device)
            plans[:, 0] = mean[:, 0]
            # The model takes `STRIDE` actions at a time. Standing still after the last one changes nothing.
            actions = F.pad(middle + unit * plans, (0, 0, 0, -self.replan % STRIDE)).flatten(0, 1)
            here = first
            for step in actions.split(STRIDE, 1):
                here = self.mind.step(here, step.flatten(1))
            apart = (here - goals).flatten(1).square().sum(1).view(shape[:2])
            best = plans[each, apart.topk(self.elites, largest=False).indices]
            mean, spread = best.mean(1, keepdim=True), best.std(1, keepdim=True)
        return (middle + unit * mean[:, 0]).clamp(-1, 1)


def make_policy(n_envs: int, device: str, arg: str = "B") -> PlanPolicy:
    """`arg` is A, A-draws or B, the models of the results, or the path of a checkpoint."""
    return PlanPolicy(n_envs, CEM(recall(arg, device)))
