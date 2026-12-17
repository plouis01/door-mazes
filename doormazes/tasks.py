"""Benchmark tasks: the mazes, where each task starts and ends, how they are drawn, and when one counts as solved.

A task is a maze of its own with a start and a goal. The levels differ only by how many doors the maze has: none, one or
two. On every level, the solver, which knows the maze, takes exactly STEPS steps to the goal, the ways to the buttons
included. Every door has to be opened on the way, and costs a detour. A task is solved as soon as the agent's centre is
within TOLERANCE of the goal, within TIME_LIMIT steps.

Every task takes foresight. A walker that sees the walls only up to SIGHT cells away, remembers all that it has seen
and is told which button comes next does not solve it in time. Nor does it if it goes against its judgement at the
first, second, third or fourth fork of each part of the way. The tasks that it solves are left out.

    tasks = sample_tasks(400, doors=1, seed=1001)    # a level's tasks, see Tasks
    judge = Judge(tasks.target)
    tasks.reset()
    for t in range(TIME_LIMIT):
        ...tasks.step(actions, ~judge.solved)...
        judge.update(tasks.position)                  # judge.solved, judge.solved_at
"""

from __future__ import annotations

from functools import partial

import numpy as np

from .maze import (
    CLEAR,
    SIZE,
    Layout,
    cell_at,
    corners,
    distances,
    draw_buttons,
    draw_mazes,
    joined,
    leave,
    move,
    neighbours,
    through_doors,
)
from .rules import Solver, Told, Walker

LEVELS = {"none": 0, "one": 1, "two": 2}  # Doors per maze.
STEPS = 60  # That the solver takes on every task.
TIME_LIMIT = 90  # 1.5 times that.
TOLERANCE = 0.5  # Cells between the agent's centre and the goal. Less than 2 * CLEAR, so never through a wall.
SIGHT = 2  # Of the walker whose tasks are left out.
FORKS = 1, 2, 3, 4  # Where it goes against its judgement.
ROUND = 500  # Mazes drawn at a time.


class Tasks:
    """B tasks, and the agent in each of them.

    Args:
        layout: The B mazes.
        start: (B, 2) where the agent starts.
        target: (B, 2) the goal.
        far: What `through_doors` says of the tasks, if it is known already.
    """

    def __init__(self, layout: Layout, start: np.ndarray, target: np.ndarray, far: np.ndarray | None = None):
        self.layout, self.start, self.target, self.size = layout, start, target, layout.size
        self.rows, self.scenes, self.press = np.arange(len(start)), layout.scenes(), layout.presses()
        self.far = through_doors(layout, cell_at(target, self.size)) if far is None else far
        self.position, self.scene = start.copy(), np.zeros(len(start), int)

    def __getitem__(self, tasks: np.ndarray) -> Tasks:
        """Some of the tasks, given as numbers or as (B,) bool."""
        return Tasks(self.layout[tasks], self.start[tasks], self.target[tasks], self.far[tasks])

    def __len__(self) -> int:
        return len(self.start)

    def reset(self) -> None:
        """Put every agent back at its start, with all doors closed."""
        self.position = self.start.copy()
        self.scene = self.press[self.rows, self.cell]

    @property
    def cell(self) -> np.ndarray:
        """(B,) the cell that the agent is in."""
        return cell_at(self.position, self.size)

    @property
    def open(self) -> np.ndarray:
        """(B, C, 4) bool, the open sides of each cell now. A closed door is like a wall."""
        return self.scenes[self.rows, self.scene]

    @property
    def ahead(self) -> np.ndarray:
        """(B, C) how many sides the shortest way to the goal crosses from each cell, as the doors are now."""
        return self.far[self.rows, self.scene, :-1]

    def success(self) -> np.ndarray:
        """(B,) bool, the tasks whose agent is at the goal."""
        return np.linalg.norm(self.position - self.target, axis=1) < TOLERANCE

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        """Apply (B, 2) actions to the tasks where `active` (B,) is true. An agent that comes into the cell of a button
        opens its door."""
        sides = self.scenes.reshape(-1, *self.scenes.shape[2:])
        after = move(self.position, actions, sides, self.rows * self.scenes.shape[1] + self.scene)
        self.position = np.where(active[:, None], after, self.position)
        self.scene = np.where(active, self.scene | self.press[self.rows, self.cell], self.scene)

    def onward(self, tasks: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """(N,) tasks and (N,) cells of their mazes -> (N,) the side where the shortest way to the goal goes on, by way
        of the buttons that it takes."""
        scene, beside = self.scene[tasks] | self.press[tasks, cells], neighbours(self.size)[cells]
        beyond = self.far[tasks[:, None], scene[:, None] | self.press[tasks[:, None], beside], beside]
        return np.where(self.scenes[tasks, scene, cells], beyond, np.inf).argmin(1)

    def leave(self, side: np.ndarray) -> np.ndarray:
        """(B,) sides -> (B, 2) actions that leave the current cell through the middle of that side, at full speed. In
        the goal's cell, actions that head for the goal."""
        return leave(self.position, self.target, side, self.size)

    def best_actions(self) -> np.ndarray:
        """(B, 2) the solver's actions: follow the shortest way, by way of the buttons."""
        return self.leave(self.onward(self.rows, self.cell))

    def order(self) -> np.ndarray:
        """(B, D) the doors in the order in which the shortest way from the start opens them."""
        cell, scene, self.scene = cell_at(self.start, self.size), self.scene, np.zeros_like(self.scene)
        opened, ahead = np.full(self.layout.doors.shape, np.inf), self.far[self.rows, 0, cell]
        for step in range(int(ahead[np.isfinite(ahead)].max(initial=0)) + 1):
            self.scene |= self.press[self.rows, cell]
            opened = np.minimum(opened, np.where(self.scene[:, None] >> np.arange(opened.shape[1]) & 1, step, np.inf))
            there = self.ahead[self.rows, cell] == 0
            cell = np.where(there, cell, neighbours(self.size)[cell, self.onward(self.rows, cell)])
        self.scene = scene
        return opened.argsort(1, kind="stable")


class Judge:
    """Tracks success for a batch of tasks, one call per step.

    solved[i] becomes True at the first step that ends with the agent's centre within TOLERANCE of goal i, and
    solved_at[i] is that step's number, -1 while unsolved. Once solved, a task stays solved.
    """

    def __init__(self, target: np.ndarray):
        self.target, self.steps = target, 0
        self.solved = np.zeros(len(target), bool)
        self.solved_at = np.full(len(target), -1)

    def update(self, position: np.ndarray) -> np.ndarray:
        self.steps += 1
        new = (np.linalg.norm(position - self.target, axis=1) < TOLERANCE) & ~self.solved
        self.solved_at[new] = self.steps
        self.solved |= new
        return self.solved


def sample_tasks(n: int, doors: int, seed: int, steps: int = STEPS, sight: int | None = SIGHT) -> Tasks:
    """n tasks of a level from a seed (same seed, same tasks). With a larger n, the first ones stay the same.

    Draws mazes with a random goal and doors on the way to it, tries a start in every cell, and keeps one of those that
    fit the level in each maze.

    Args:
        n: Number of tasks.
        doors: Doors in each maze: 0, 1 or 2.
        seed: Draws the tasks.
        steps: How many steps every task takes the solver.
        sight: Leave out the tasks that a walker with this sight solves within the time limit, told which button comes
            next, with or without going against its judgement at one of the `FORKS`. None leaves out nothing.
    """
    rng, parts, found, limit = np.random.default_rng([seed, 6]), [], 0, round(1.5 * steps)
    while found < n:
        if len(parts) > 1000:
            raise ValueError(f"hardly any maze with {doors} doors has a task of {steps} steps")
        layout, goal = draw_detours(rng, ROUND, SIZE, doors)
        far = through_doors(layout, goal)
        maze, cell = np.nonzero(able(layout, goal, far, steps))
        inside = rng.uniform(CLEAR, 1 - CLEAR, (2, ROUND, SIZE**2, 2))
        target = corners(goal, SIZE) + inside[0, :, 0]
        tasks = Tasks(layout[maze], corners(cell, SIZE) + inside[1, maze, cell], target[maze], far[maze])
        fits = arrival(tasks, Solver(), steps) == steps
        tasks, maze = tasks[fits], maze[fits]
        for against in [] if sight is None else [(), *((fork,) for fork in FORKS)]:
            late = arrival(tasks, Told(partial(Walker, sight, against)), limit) > limit
            tasks, maze = tasks[late], maze[late]
        order = rng.permutation(len(maze))
        tasks = tasks[np.sort(order[np.unique(maze[order], return_index=True)[1]])]  # One task per maze.
        parts.append(tasks)
        found += len(tasks)
    starts, targets = (np.concatenate([getattr(x, name) for x in parts]) for name in ("start", "target"))
    every = Tasks(joined([x.layout for x in parts]), starts, targets)
    return every[np.arange(n)]


def arrival(tasks: Tasks, policy, limit: int) -> np.ndarray:
    """(B,) how many steps a policy with the true state takes to each goal, infinity if more than `limit`."""
    tasks.reset()
    policy.start(tasks)
    arrived = np.full(len(tasks), np.inf)
    for step in range(1, limit + 1):
        active = np.isinf(arrived)
        if not active.any():
            break
        tasks.step(policy.act(tasks, active, limit + 1 - step), active)
        arrived[active & tasks.success()] = step
    return arrived


def draw_detours(rng: np.random.Generator, number: int, size: int, doors: int) -> tuple[Layout, np.ndarray]:
    """Random mazes with a random goal in each, the (M,) cells of which come second. The first door is somewhere on the
    way to the goal from a random cell. The second one is somewhere on the way from there to the first button, and on to
    the goal. The buttons are in random cells. Most doors in random places would be in dead ends, and not matter."""
    open, goal = draw_mazes(rng, number, size), rng.integers(size**2, size=number)
    here = (goal + rng.integers(1, size**2, size=number)) % size**2  # Not the goal itself.
    sides, buttons = np.zeros((number, 0), int), np.zeros((number, 0), int)
    for _ in range(doors):
        stops = [here, *buttons.T, goal]  # The way goes from one to the next.
        ways = [distances(open, stop) for stop in stops[1:]]
        long = np.stack([way[np.arange(number), stop] for way, stop in zip(ways, stops)])  # (K, M) the parts of it.
        at = (rng.random(number) * long.sum(0)).astype(int)  # How many sides of it come before the door.
        side = np.zeros(number, int)
        for way, stop, part in zip(ways, stops, long):
            mine = (at >= 0) & (at < part)
            side = np.where(mine, crossing(open, way, stop, np.where(mine, at, 0)), side)
            at = np.where(at >= 0, at - part, at).astype(int)
        button = draw_buttons(rng, side, np.column_stack([buttons, goal]), size)
        sides, buttons = np.column_stack([sides, side]), np.column_stack([buttons, button])
    return Layout(open, sides, buttons), goal


def crossing(open: np.ndarray, far: np.ndarray, cell: np.ndarray, number: np.ndarray) -> np.ndarray:
    """(M,) the side that the shortest way crosses after `number` (M,) others, as 4 * cell + side. The (M, C) `far` say
    how far each cell is from where the way leads, and (M,) `cell` where it starts."""
    mazes, beside = np.arange(len(open)), neighbours(round(open.shape[1] ** 0.5))
    far = np.column_stack([far, np.full(len(open), np.inf)])
    for step in range(int(number.max(initial=0)) + 1):
        side = np.where(open[mazes, cell], far[mazes[:, None], beside[cell]], np.inf).argmin(1)
        cell = np.where(step < number, beside[cell, side], cell)
    return 4 * cell + side


def able(layout: Layout, goal: np.ndarray, far: np.ndarray, steps: int) -> np.ndarray:
    """(M, C) bool, the cells where a task with this goal may start: every door has an opening of its own, has to be
    opened on the way there and costs a detour, and the way is as long as those that the solver takes about that many
    steps for. The (M, S, C + 1) `far` are from `through_doors`."""
    way, closed = far[:, 0, :-1], (layout.open & ~layout.scenes()[:, 0]).sum((1, 2))  # Two sides for each opening.
    result = (way >= 0.28 * steps) & (way <= 0.4 * steps) & (layout.presses()[:, :-1] == 0)
    result &= closed[:, None] == 2 * layout.doors.shape[1]
    for door in range(layout.doors.shape[1]):
        needed = np.isinf(through_doors(layout, goal, never=door)[:, 0, :-1])
        result &= needed & (far[:, 1 << door, :-1] < way)
    return result


def save(path: str, seed: int, n: int = 400) -> None:
    """Write n tasks of every level, drawn with a seed, into an .npz file as the grader reads them."""
    arrays = {}
    for level, doors in LEVELS.items():
        tasks = sample_tasks(n, doors, seed)
        arrays |= {
            f"{level}_open": tasks.layout.open,
            f"{level}_doors": tasks.layout.doors.astype(np.int16),
            f"{level}_buttons": tasks.layout.buttons.astype(np.int16),
            f"{level}_start": tasks.start,
            f"{level}_target": tasks.target,
        }
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Draw the tasks of every level for a seed: data/dev.npz is seed 1001.")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    save(a.out, a.seed, a.tasks)
