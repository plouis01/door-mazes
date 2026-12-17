"""The world: mazes with doors and buttons, and how the agent moves in them.

A maze has SIZE x SIZE cells. Positions are in cells: cell (x, y) has its lower corner at (x, y) and the number
x * SIZE + y, and y points up. Each side of a cell is open or a wall, and only one way leads from any cell to any other.

Some openings have a door. It is closed at first and stops the agent like a wall. Its button is in another cell, at
least APART cells from the door as the crow flies. As soon as the agent is in the button's cell, the button and its door
are gone for good. A scene says which doors are open: door d is if bit d of its number is set. In scene 0, all are
closed.

The agent is a disc that slides along the walls. An action moves it by up to SPEED cells along each axis, in SUBSTEPS
parts, so that it never jumps a wall. A post stands on every corner of a cell, whether or not a wall meets it.

    layout = draw_doors(rng, draw_mazes(rng, 10, SIZE), 2)     # 10 mazes with 2 doors each
    sides = layout.scenes()                                      # (10, 4, 64, 4) the open sides in each scene
    positions = move(positions, actions, sides[:, 0])            # one step with all doors closed
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

SIZE = 8  # Cells along each side of a maze.
# Lengths are in cells.
RADIUS = 0.2  # Of the agent.
WALL = 0.1  # Half the thickness of a wall. Its ends are round.
CLEAR = RADIUS + WALL  # The agent's centre never gets closer than this to the middle line of a wall.
SPEED = 0.25  # Per step, along each axis, at an action of 1.
SUBSTEPS = 2  # Per step, so that the agent moves less than CLEAR at a time and cannot jump a wall.
APART = 3.0  # How far a button is from its door at least, as the crow flies, so that what it does happens far away.
MOST = 2  # Doors in a maze, at most.

WAYS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])  # The sides of a cell. The opposite of a side is 2 further on.


@dataclass(frozen=True)
class Layout:
    """M mazes with D doors each.

    Attributes:
        open: (M, C, 4) bool, the open sides of each cell once all doors are open.
        doors: (M, D) the side of a cell where each door is, as 4 * cell + side.
        buttons: (M, D) the cell where the button of each door is.
    """

    open: np.ndarray
    doors: np.ndarray
    buttons: np.ndarray

    def __getitem__(self, mazes: np.ndarray) -> Layout:
        return Layout(self.open[mazes], self.doors[mazes], self.buttons[mazes])

    def __len__(self) -> int:
        return len(self.open)

    @property
    def size(self) -> int:
        return round(self.open.shape[1] ** 0.5)

    def scenes(self) -> np.ndarray:
        """(M, S, C, 4) bool, the open sides of each cell in each of the S = 2**D scenes."""
        mazes, number = np.arange(len(self.open)), 2 ** self.doors.shape[1]
        result = np.repeat(self.open[:, None], number, 1)
        for door, (cell, side) in enumerate(zip(*np.divmod(self.doors.T, 4))):
            other = neighbours(self.size)[cell, side]
            for scene in range(number):
                if not scene >> door & 1:
                    result[mazes, scene, cell, side] = result[mazes, scene, other, (side + 2) % 4] = False
        return result

    def presses(self) -> np.ndarray:
        """(M, C + 1) which doors open when the agent comes into each cell, as bits. The last column is beyond the
        border."""
        result = np.zeros((len(self.open), self.open.shape[1] + 1), int)
        for door, button in enumerate(self.buttons.T):
            result[np.arange(len(result)), button] |= 1 << door
        return result


def joined(layouts: list[Layout]) -> Layout:
    return Layout(*(np.concatenate([getattr(x, name) for x in layouts]) for name in ("open", "doors", "buttons")))


def draw_mazes(rng: np.random.Generator, number: int, size: int = SIZE) -> np.ndarray:
    """(N, C, 4) bool, the open sides of each cell, in random mazes.

    A maze starts as one cell. Again and again, open a side that leads from it to a new cell, at random among all such
    sides (Prim's algorithm, randomised), until every cell is part of it. Then one way leads from any cell to any other.
    """
    beside, cells, rows = neighbours(size), size**2, np.arange(number)
    open, reached = np.zeros((number, cells, 4), bool), np.zeros((number, cells + 1), bool)
    reached[:, cells] = True  # Beyond the border is no new cell.
    reached[rows, rng.integers(cells, size=number)] = True
    for _ in range(cells - 1):
        choice = reached[:, :-1, None] & ~reached[:, beside]
        cell, side = np.divmod(np.where(choice, rng.random(open.shape), -1).reshape(number, -1).argmax(1), 4)
        other = beside[cell, side]
        open[rows, cell, side] = open[rows, other, (side + 2) % 4] = reached[rows, other] = True
    return open


def draw_doors(rng: np.random.Generator, open: np.ndarray, doors: int) -> Layout:
    """Random doors in (M, C, 4) mazes: each in a random opening, and its button in a random cell `APART` from it."""
    once = open & (np.arange(4) < 2)  # Each opening belongs to two cells. Count it for one of them.
    sides = np.argsort(np.where(once, rng.random(open.shape), -1).reshape(len(open), -1), 1)[:, ::-1][:, :doors]
    buttons = np.full((len(open), doors), -1)
    for door in range(doors):
        buttons[:, door] = draw_buttons(rng, sides[:, door], buttons, round(open.shape[1] ** 0.5))
    return Layout(open, sides, buttons)


def draw_buttons(rng: np.random.Generator, sides: np.ndarray, taken: np.ndarray, size: int) -> np.ndarray:
    """(M,) a random cell for the button of each door, given the (M,) sides where the doors are: `APART` from the door,
    and none of the (M, K) cells that are taken."""
    cell, side = np.divmod(sides, 4)
    able = np.linalg.norm(middles(size)[cell, None] + 0.5 * WAYS[side, None] - middles(size), axis=-1) >= APART
    able &= ~(taken[:, :, None] == np.arange(size**2)).any(1)
    return np.where(able, rng.random(able.shape), -1).argmax(1)


@cache
def neighbours(size: int) -> np.ndarray:
    """(C, 4) the cell beyond each side of each cell, or C where the maze ends."""
    cells = np.stack(np.divmod(np.arange(size**2), size), -1)[:, None] + WAYS
    return np.where(((cells >= 0) & (cells < size)).all(-1), cells @ [size, 1], size**2)


def distances(open: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """(N, C, 4) mazes, (N,) cells -> (N, C) how many sides the shortest way from each cell to the goal crosses, or
    infinity where there is none."""
    rows, beside = np.arange(len(open)), neighbours(round(open.shape[1] ** 0.5))
    far = np.full((len(open), open.shape[1] + 1), np.inf)  # The last column is beyond the border.
    far[rows, goal] = 0
    while True:
        closer = np.minimum(far[:, :-1], np.where(open, far[:, beside], np.inf).min(-1) + 1)
        if (closer == far[:, :-1]).all():
            return closer
        far[:, :-1] = closer


def through_doors(layout: Layout, goal: np.ndarray, never: int | None = None) -> np.ndarray:
    """(M, S, C + 1) how many sides the shortest way to the (M,) goal cells crosses from each cell in each scene, by way
    of the buttons that it takes, or infinity where there is none. The last column is beyond the border. The button of
    door `never` does nothing."""
    sides, press, beside = layout.scenes(), layout.presses(), neighbours(layout.size)
    if never is not None:
        press &= ~(1 << never)
    mazes, scenes, cells, _ = sides.shape
    after = np.arange(scenes)[:, None, None] | press[:, None, beside]  # (M, S, C, 4) the scene once it has gone there.
    there = (np.arange(mazes)[:, None, None, None] * scenes + after) * (cells + 1) + beside
    far = np.full((mazes, scenes, cells + 1), np.inf)
    far[np.arange(mazes), :, goal] = 0
    while True:
        closer = np.minimum(far[..., :-1], np.where(sides, far.ravel()[there], np.inf).min(-1) + 1)
        if (closer == far[..., :-1]).all():
            return far
        far[..., :-1] = closer


def corners(cells: np.ndarray, size: int = SIZE) -> np.ndarray:
    """(N,) cells -> (N, 2) the coordinates of their lower corners."""
    return np.stack(np.divmod(cells, size), -1).astype(float)


def middles(size: int = SIZE) -> np.ndarray:
    """(C, 2) the middle of each cell."""
    return np.stack(np.divmod(np.arange(size**2), size), -1) + 0.5


def cell_at(positions: np.ndarray, size: int = SIZE) -> np.ndarray:
    """(..., 2) positions -> (...) the cells that they are in."""
    corner = np.floor(positions)
    return (corner[..., 0] * size + corner[..., 1]).astype(int)


def leave(position: np.ndarray, target: np.ndarray, side: np.ndarray, size: int = SIZE) -> np.ndarray:
    """(B, 2) actions that leave the cell of each (B, 2) position through the middle of its (B,) side, at full speed. In
    the cell of the (B, 2) target, actions that head for the target."""
    point = np.floor(position) + 0.5 + 0.75 * WAYS[side]
    home = cell_at(position, size) == cell_at(target, size)
    return np.clip((np.where(home[:, None], target, point) - position) / SPEED, -1, 1)


def move(positions: np.ndarray, actions: np.ndarray, open: np.ndarray, maze: np.ndarray | None = None) -> np.ndarray:
    """(N, 2) positions after one step, sliding along walls.

    Args:
        positions: (N, 2) where the agents are.
        actions: (N, 2) the share of SPEED along each axis, clipped to [-1, 1].
        open: (M, C, 4) bool, the open sides of each cell in some mazes, as they are now. A closed door is a wall.
        maze: (N,) which of these mazes each agent is in. By default, each agent has its own.
    """
    maze = np.arange(len(open)) if maze is None else maze
    step = np.clip(actions, -1, 1) * SPEED / SUBSTEPS
    for _ in range(SUBSTEPS):
        after = between_walls(positions + step, np.floor(positions), open, maze)
        positions = between_walls(after, np.floor(after), open, maze)
        # Now only the corners of the cell can be too close: a post stands on each.
        post = np.round(positions)
        gap = np.linalg.norm(positions - post, axis=1)
        near = np.flatnonzero(gap < CLEAR)
        away = (positions[near] - post[near]) * CLEAR / np.maximum(gap[near], 1e-9)[:, None]
        positions[near] = post[near] + away
    return positions


def between_walls(positions: np.ndarray, corner: np.ndarray, open: np.ndarray, maze: np.ndarray) -> np.ndarray:
    """(N, 2) positions, moved out of the walls on the sides of the cell whose lower corner is at (N, 2) `corner`."""
    sides = open[maze, cell_at(corner, round(open.shape[1] ** 0.5))]
    low = np.where(sides[:, 2:], -np.inf, corner + CLEAR)
    return np.clip(positions, low, np.where(sides[:, :2], np.inf, corner + 1 - CLEAR))
