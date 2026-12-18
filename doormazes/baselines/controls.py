"""Controls for the search with a world model: what it solves if part of the job is done for the model.

- `perfect`: the true physics take the place of the model. What they solve and a model doesn't is up to the model, not
  to the search.
- `told`: the model gets the next button as its goal, and after the last one the goal. So it needn't know what a button
  does, and someone has planned the order of the buttons for it.
- `seen`: the true physics say what happens, but the model has to tell where the agent is, and whether something has
  changed. What they solve and the model doesn't is up to its predictions.

They read the true state, so they run in the grader's process:

    python -m doormazes.reference --baseline perfect --split dev
    python -m doormazes.reference --baseline told --model A --device cuda --split dev --tasks 100
    python -m doormazes.reference --baseline seen --model B --device cuda --split dev --tasks 100
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ..maze import cell_at, move
from ..rules import Told
from .frames import Camera
from .search import BELIEVE, SPEED, Mind, Searcher, checkpoint
from .world import STRIDE, in_parts, load

if TYPE_CHECKING:
    from ..tasks import Tasks


class Searching:
    """The search, as a policy with the true state. It searches for a task whenever it has played its plan.

    Args:
        mind: Makes what it imagines with from the tasks: what `Searcher` needs, and `now`, which gives the states of
            some tasks as they are.
    """

    def __init__(self, mind: Callable[[Tasks], Exact | Shown]):
        self.mind = mind

    @torch.no_grad()
    def start(self, tasks: Tasks) -> None:
        self.searcher, number = Searcher(self.mind(tasks)), len(tasks.start)
        self.rows, self.left = np.arange(number), np.zeros(number, int)  # Steps of the plan still to play.
        self.plan = np.zeros((number, self.searcher.replan, 2))

    @torch.no_grad()
    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        searcher, look = self.searcher, np.flatnonzero(active & (self.left == 0))
        for some in np.split(look, np.arange(searcher.together, len(look), searcher.together)):
            if len(some):
                plans = searcher.search(searcher.tensor(some), searcher.mind.now(tasks, some))
                self.plan[some], self.left[some] = plans.numpy(), searcher.replan
        actions = self.plan[self.rows, -self.left]
        self.left[active] -= 1
        return actions


class Exact:
    """The true physics in place of a world model. A state is where the agent is, which doors are open (the number of
    the scene) and the number of the task, all in float64 on the CPU."""

    passing = changing = BELIEVE  # It makes no mistakes.
    device = torch.device("cpu")

    def __init__(self, tasks: Tasks):
        self.press, self.scenes = tasks.press, tasks.scenes.shape[1]
        self.sides = tasks.scenes.reshape(-1, *tasks.scenes.shape[2:])
        every = np.arange(len(tasks.target))
        self.goals = torch.from_numpy(np.column_stack([tasks.target, 0.0 * every, every]))  # Only the place counts.

    def now(self, tasks: Tasks, some: np.ndarray) -> Tensor:
        """(N,) tasks -> (N, 4) their states."""
        return torch.from_numpy(np.column_stack([tasks.position[some], tasks.scene[some], some]))

    def step(self, states: Tensor, actions: Tensor) -> Tensor:
        """(N, 4) states and the (N, 4) next two actions -> the states after them."""
        here, scene, task = apart(states)
        for action in np.split(actions.numpy().astype(float), STRIDE, 1):
            here = move(here, action, self.sides, task * self.scenes + scene)
            scene = scene | self.press[task, cell_at(here)]
        return torch.from_numpy(np.column_stack([here, scene, task]))

    def place(self, states: Tensor) -> Tensor:
        """(N, 2) where the agent is, in steps of the model at full speed."""
        return states[:, :2] / (STRIDE * SPEED)

    def events(self, before: Tensor, after: Tensor, actions: Tensor) -> np.ndarray:
        """The doors that have opened, as in `Mind.events`. Each has a number of its own in place of a cell, far from
        the others."""
        (was, closed, _), (now, scene, _) = apart(before), apart(after)
        door, was, now = np.where(scene > closed, 100 * (scene - closed), -1), np.floor(was), np.floor(now)
        return np.column_stack([door, door, now, (now != was).any(1)]).astype(int)


def apart(states: Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, 4) states of `Exact` -> (N, 2) the positions, (N,) the scenes and (N,) the tasks."""
    here, (scene, task) = states[:, :2].numpy(), states[:, 2:].numpy().astype(int).T
    return here, scene, task


class Shown(Mind):
    """A world model, as the search uses it, which sees the tasks as a graded policy would.

    Args:
        model: A, A-draws or B, or the path of a checkpoint.
        device: Where it runs.
        tasks: The tasks.
    """

    def __init__(self, model: str, device: str, tasks: Tasks):
        super().__init__(*load(checkpoint(model), torch.device(device)))
        self.scenes = tasks.scenes.shape[1]
        task, scene = np.divmod(np.arange(len(tasks.target) * self.scenes), self.scenes)
        self.camera = Camera(tasks.layout[task], scene, self.device)
        last = np.full(len(tasks.target), self.scenes - 1)  # The goal images show no doors.
        self.goals = self.shown(np.arange(len(last)), tasks.target, last)

    def shown(self, task: np.ndarray, places: np.ndarray, scene: np.ndarray) -> Tensor:
        """(N,) tasks, (N, 2) where the agent is in them, and their (N,) scenes -> (N, C, 8, 8) what the model sees."""
        maze = torch.from_numpy(task * self.scenes + scene).to(self.device)
        places = torch.from_numpy(places).to(self.device, torch.float32)
        return in_parts(lambda *some: self.world.encode(self.camera(*some)), maze, places)

    def now(self, tasks: Tasks, some: np.ndarray) -> Tensor:
        """(N,) tasks -> (N, C, 8, 8) what the model sees of them now."""
        return self.shown(some, tasks.position[some], tasks.scene[some])


class Seen(Exact):
    """The true physics in place of a world model's predictions, seen through that model. A state is as in `Exact`, and
    the arguments are those of `Shown`."""

    def __init__(self, model: str, device: str, tasks: Tasks):
        super().__init__(tasks)
        self.model = Shown(model, device, tasks)
        self.goals[:, 2] = self.scenes - 1  # With all doors open, as in the goal images.

    def place(self, states: Tensor) -> Tensor:
        return self.model.place(self.frames(states))

    def events(self, before: Tensor, after: Tensor, actions: Tensor) -> np.ndarray:
        before, after = self.frames(before), self.frames(after)
        return self.model.counted(after - before, before, after)

    def frames(self, states: Tensor) -> Tensor:
        """(N, 4) states -> (N, C, 8, 8) what the model sees of them."""
        here, scene, task = apart(states)
        return self.model.shown(task, here, scene)


def controls(kind: str, model: str, device: str) -> dict[str, Callable[[], object]]:
    """The controls of a kind by the name used in reports."""
    if kind == "perfect":
        return {"Search with perfect predictions": partial(Searching, Exact)}
    if kind == "told":
        mind = partial(Shown, model, device)
        return {f"{model}, told which button comes next": partial(Told, partial(Searching, mind))}
    return {f"Perfect predictions, seen through {model}": partial(Searching, partial(Seen, model, device))}
