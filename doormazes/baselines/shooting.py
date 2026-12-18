"""Shooting with the true physics: how LeWM, PLDM and others plan, with a model that makes no mistakes.

They try out sequences of actions in their model, and go on from those that end nearest to the goal (the cross-entropy
method). Here the model is exact, and "near" is the straight line to the goal. So this shows how far the recipe gets
when only its distance is to blame.

    python -m doormazes.reference --baseline shooting --split dev    # alone, and told which button comes next

It draws its sequences for all tasks of a batch together, so its outcomes depend on which tasks it plays at a time.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ..maze import move
from ..rules import Told

if TYPE_CHECKING:
    from ..tasks import Tasks


def straight(tasks: Tasks, which: np.ndarray, here: np.ndarray) -> np.ndarray:
    """(N,) tasks and (N, 2) positions in their mazes -> (N,) the distance to the goal, as if there were no walls."""
    return np.linalg.norm(here - tasks.target[which], axis=1)


class Shooting:
    """Plan with the cross-entropy method, play the first actions of the plan, and plan again. It takes a closed door
    for a wall, like a model that doesn't know what a button does.

    Args:
        seed: Draws the sequences.
        horizon: Steps that it looks ahead.
        hold: Steps that each action of a sequence is held for.
        replan: Steps to play before it plans again.
        samples: Sequences per round.
        elites: How many of them the next round is drawn around.
        rounds: Rounds per plan.
        cost: How far from the goal a sequence ends, like `straight`.
    """

    def __init__(
        self,
        seed: int = 0,
        horizon: int = 24,
        hold: int = 4,
        replan: int = 4,
        samples: int = 1000,
        elites: int = 20,
        rounds: int = 10,
        cost: Callable[[Tasks, np.ndarray, np.ndarray], np.ndarray] = straight,
    ):
        self.seed, self.blocks, self.hold, self.replan = seed, horizon // hold, hold, replan
        self.samples, self.elites, self.rounds, self.cost = samples, elites, rounds, cost

    def start(self, tasks: Tasks) -> None:
        self.rng, self.played = np.random.default_rng([self.seed, 5]), 0
        self.plan = np.zeros((len(tasks.start), self.blocks, 2))

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        step = self.played % self.replan
        if step == 0:
            self.plan[active] = self.search(tasks, np.flatnonzero(active))
        self.played += 1
        return self.plan[:, step // self.hold].copy()

    def search(self, tasks: Tasks, some: np.ndarray) -> np.ndarray:
        """(N,) tasks -> (N, K, 2) the best sequence of K actions found for each."""
        shape, each, open = (len(some), self.samples, self.blocks, 2), np.arange(len(some)), tasks.open
        which, mean, spread = some.repeat(self.samples), np.zeros(shape)[:, 0], np.ones(shape)[:, 0]
        best, least = mean.copy(), np.full(len(some), np.inf)
        for _ in range(self.rounds):
            actions = np.clip(mean[:, None] + spread[:, None] * self.rng.standard_normal(shape), -1, 1)
            here = tasks.position[which]
            for block in range(self.blocks):
                for _ in range(self.hold):
                    here = move(here, actions[:, :, block].reshape(-1, 2), open, which)
            cost = self.cost(tasks, which, here).reshape(shape[:2])
            order = cost.argsort(1)[:, : self.elites]
            chosen, lowest = actions[each[:, None], order], cost[each, order[:, 0]]
            mean, spread, better = chosen.mean(1), chosen.std(1), lowest < least
            best[better], least[better] = chosen[better, 0], lowest[better]
        return best


def shooters(seed: int) -> dict[str, Callable[[], object]]:
    """Shooting by the name used in reports, alone and told which button comes next. `seed` draws its sequences."""
    shooting = partial(Shooting, seed)
    return {"Shooting 24 steps ahead": shooting, "Shooting 24 steps ahead, told the buttons": partial(Told, shooting)}
