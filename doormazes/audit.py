"""Door Mazes as a benchmark that wmaudit can audit (https://github.com/plouis01/wmaudit): what do policies solve that
learn nothing, and does the play give answers away?

    pip install "doormazes[audit] @ git+https://github.com/plouis01/door-mazes"
    wmaudit doormazes.audit:none doormazes.audit:one doormazes.audit:two --seeds 1001    # the dev set

Seeds 1001 and 1002 are the dev and test sets as the grader reads them. Other seeds draw tasks of their own.
"""

from __future__ import annotations

from functools import cache

import numpy as np

try:
    from wmaudit import Benchmark, Recording, Symmetry, View
except ImportError as error:
    raise ImportError("this needs wmaudit: pip install wmaudit") from error

from .grade import N_TASKS, SEEDS, task_set
from .maze import CLEAR, MOST, SIZE, SPEED, WAYS, Layout, cell_at, middles, neighbours
from .play import SIZES, generate, maze_of
from .tasks import TIME_LIMIT, TOLERANCE


class Doors(Benchmark):
    """A level of Door Mazes.

    Views:
        state: The agent's position, which sides of cells are open now, and where the doors and buttons are that are
            left.
        position: The agent's position alone, so that moves recorded in another maze match at the same place.

    Args:
        level: "none", "one" or "two".
        seed: Draws the tasks.
        tasks: Number of tasks.
        episodes: Episodes of play to copy from.
    """

    budget = TIME_LIMIT
    # The maze is made of equal cells, so a piece may be shifted by whole cells, turned by quarter turns and mirrored.
    symmetry = {"position": Symmetry("XY", "xy", "uv", turns=4, mirror=True, grid=1 / TOLERANCE)}

    def __init__(self, level: str, seed: int, tasks: int = N_TASKS, episodes: int = SIZES["400k"]):
        split = {number: name for name, number in SEEDS.items()}.get(seed)
        self.tasks = task_set(split, level, tasks, None if split else seed)
        self.name, self.recording = f"door-mazes-{level}", recording(episodes)
        self.source = np.full(tasks, -1)  # No task was cut from the play.

    def reset(self) -> None:
        self.tasks.reset()

    def state(self, view: str) -> np.ndarray:
        tasks = self.tasks
        return features(tasks.position, tasks.layout, tasks.scene, view)

    def goal(self, view: str) -> np.ndarray:
        """As it is once the agent is there: all doors are open."""
        last = np.full(len(self.tasks), self.tasks.scenes.shape[1] - 1)
        return features(self.tasks.target, self.tasks.layout, last, view)

    def success(self) -> np.ndarray:
        return self.tasks.success()

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        self.tasks.step(actions, active)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, self.tasks.start.shape)

    def rest_actions(self) -> np.ndarray:
        return np.zeros_like(self.tasks.start)

    def straight_actions(self) -> np.ndarray:
        """Full speed along the line to the goal. The agent slides along the walls that it runs into."""
        way = (self.tasks.target - self.tasks.position) / SPEED
        return way / np.maximum(np.abs(way).max(1, keepdims=True), 1)

    def best_actions(self, steps_left: int) -> np.ndarray:
        return self.tasks.best_actions()

    def fits(self, view: str, task: int, paths: np.ndarray) -> np.ndarray:
        """A piece fits if it never comes more than 0.1 cells too close to a wall, and crosses only sides that are open
        when it gets there: it may press a button on its way."""
        tasks, at = self.tasks, np.clip(paths * TOLERANCE, 1e-6, SIZE - 1e-6)  # (N, L, 2) in cells.
        inside = ((paths > 0) & (paths * TOLERANCE < SIZE)).all((1, 2))
        cell, sides = cell_at(at), tasks.scenes[task]
        scene = np.bitwise_or.accumulate(tasks.press[task, cell], 1) | tasks.scene[task]  # (N, L) after each step.
        before, after = cell[:, :-1], cell[:, 1:]
        through = ((neighbours(SIZE)[before] == after[..., None]) & sides[scene[:, :-1], before]).any(-1)
        place, least = at - np.floor(at), CLEAR - 0.1
        room = np.concatenate([1 - place, place], -1)  # (N, L, 4) how far each side of the cell is.
        free = (sides[scene, cell] | (room >= least)).all((1, 2))
        free &= (np.linalg.norm(place - np.round(place), axis=-1) >= least).all(1)  # A post stands on each corner.
        return inside & free & ((before == after) | through).all(1)


def none(seed: int) -> Doors:
    return Doors("none", seed)


def one(seed: int) -> Doors:
    return Doors("one", seed)


def two(seed: int) -> Doors:
    return Doors("two", seed)


@cache
def recording(episodes: int) -> Recording:
    """The play, as wmaudit reads it."""
    arrays = generate(episodes)["arrays"]
    layout, frames = maze_of(arrays, np.arange(episodes)), arrays["position"].shape[1]
    positions, scenes = arrays["position"].numpy(), arrays["scene"].numpy().astype(int)
    actions = np.pad(arrays["action"].numpy(), ((0, 0), (0, 1), (0, 0)))  # None follows an episode's last frame.
    views = {}
    for view in "state", "position":
        seen = [features(positions[:, t], layout, scenes[:, t], view).astype(np.float32) for t in range(frames)]
        views[view] = View(*[np.stack(seen, 1)] * 2)  # A goal is described like a state.
    return Recording(actions, np.full(episodes, frames), views)


def features(positions: np.ndarray, layout: Layout, scene: np.ndarray, view: str) -> np.ndarray:
    """(M, 2) positions in M mazes, and the (M,) scenes -> (M, D) what a view shows of them, in tolerances. In the state
    view, every wall that only one of two mazes has puts them 1 further apart, so states of different mazes never match.
    """
    place = positions / TOLERANCE
    if view == "position":
        return place
    open = layout.scenes()[np.arange(len(scene)), scene]
    inner = neighbours(SIZE)[:, :2] < SIZE**2  # Each wall once, without the border.
    signs = np.full((len(scene), MOST, 2, 2), -9.0)  # Where doors and buttons are. Those that are gone are far off.
    for door in range(layout.doors.shape[1]):
        cell, side = np.divmod(layout.doors[:, door], 4)
        both = np.stack([middles()[cell] + 0.5 * WAYS[side], middles()[layout.buttons[:, door]]], 1)
        left = scene >> door & 1 == 0
        signs[left, door] = both[left]
    return np.concatenate([place, open[:, :, :2][:, inner], signs.reshape(len(scene), -1) / TOLERANCE], 1)
