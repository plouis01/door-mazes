"""Copying pieces of the play, moved, turned and mirrored to where the agent is now.

Of all recorded pieces of up to 100 steps whose way fits the walls here, it takes the one that would end closest to the
goal, plays the first 3 of its actions, and looks again. It learns nothing. It reads the true state, so it knows where
the agent, the goal and the walls are, and it knows that the world is the same everywhere and whichever way it is
turned. So it shows how far memory gets, with better eyes than a model that sees images.

    python -m doormazes.reference --baseline copying --split dev    # in all the ways of `copiers`

Whether a piece fits depends only on the sides of cells that it crosses. Pieces that cross the same sides and end in the
same cell share a course, so the search rules out whole courses at once. Within a course, pieces that start and end
close to each other share a block, and the search looks only into blocks that can still hold the best piece. The task is
turned and mirrored, not the recordings, which comes to the same.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

from ..maze import WAYS, cell_at, distances, middles, neighbours
from ..rules import Told

if TYPE_CHECKING:
    from ..tasks import Tasks

LENGTHS = (3, 6, 9, 12, 16, 20, 25, 32, 40, 50, 70, 100)  # Steps of the pieces.
AROUND = 4  # Cells. Pieces that lead farther away than this from the cell where they start are left out.
WIDTH = 2 * AROUND + 1
WINDOW = np.stack(np.divmod(np.arange(WIDTH**2), WIDTH), -1) - AROUND  # (81, 2) the cells around the one in the middle.
# The 8 ways to turn and mirror, as (8, 2, 2) matrices. The inverse of each is its transpose.
TURNS = np.array(
    [np.diag(signs) @ axes for axes in (np.eye(2), np.eye(2)[::-1]) for signs in product((1, -1), repeat=2)]
)
BLOCK = 128  # Pieces in a block, at most.
THREADS = 4  # Tasks to search for at a time.


def number_sides() -> tuple[np.ndarray, int]:
    """(81, 4) a number for each side of each cell of the window, the same for both cells that share it, and how many
    there are."""
    numbers: dict[tuple, int] = {}
    places = (2 * WINDOW[:, None] + WAYS).reshape(-1, 2)  # The middle of each side, in half cells.
    sides = [numbers.setdefault(tuple(place), len(numbers)) for place in places.tolist()]
    return np.reshape(sides, (-1, 4)), len(numbers)


SIDES, NUMBER = number_sides()
WORDS = -(-NUMBER // 64)
BITS = np.zeros((NUMBER, WORDS), np.uint64)  # Each side as a bit in a row of words.
BITS[np.arange(NUMBER), np.arange(NUMBER) // 64] = np.uint64(1) << (np.arange(NUMBER) % 64).astype(np.uint64)


def closed_sides(open: np.ndarray) -> np.ndarray:
    """(M, C, 4) mazes -> (M, C, 8, WORDS) the closed sides in the window around each cell, as bits, seen in each of
    the 8 ways. Beyond the border, all are closed.

    They are numbered as in a recording from the turned maze: side `way` of the cell at `offset` in its window is side
    `turn @ way` of the cell at `turn @ offset` here.
    """
    size = round(open.shape[1] ** 0.5)
    result = np.empty((*open.shape[:2], len(TURNS), WORDS), np.uint64)
    for number, turn in enumerate(TURNS):
        sides = [(WAYS == turn @ way).all(1).argmax() for way in WAYS]
        there = (middles(size)[:, None] - 0.5 + WINDOW @ turn.T).astype(int)  # (C, 81, 2)
        inside = ((there >= 0) & (there < size)).all(-1)
        closed = ~(open[:, np.where(inside, there @ [size, 1], 0)][..., sides] & inside[..., None])  # (M, C, 81, 4)
        bits = np.zeros((*open.shape[:2], 64 * WORDS), bool)
        bits[..., SIDES.ravel()] = closed.reshape(*open.shape[:2], -1)
        result[:, :, number] = np.packbits(bits, -1, bitorder="little").view("<u8")
    return result


class Pieces:
    """All pieces of the play, block by block.

    Args:
        arrays: The play, as `play.generate` makes it. This uses its positions and actions.

    Attributes:
        start, steps: (P,) the frame where each piece starts, counted through all episodes, and how long it is.
        ends: (P, 4) where it starts and where it ends, seen from the middle of the cell where it starts.
        first: (B + 1,) where the pieces of each block begin.
        low, high: (4, B) the smallest and largest numbers in `ends` of any piece of each block.
        shortest: (B,) the fewest steps of any of them.
        course: (B,) the course of each block.
        crossed, last: (K, WORDS) the sides that each course crosses, as bits, and (K,) the cell of the window where it
            ends.
    """

    def __init__(self, arrays: dict):
        positions, self.actions = arrays["position"].numpy(), arrays["action"].numpy()
        (episodes, frames, _), corner = positions.shape, np.floor(positions).astype(int)
        now, inside = np.full((episodes, frames), len(WINDOW) // 2), np.ones((episodes, frames), bool)
        crossed, parts = np.zeros((episodes, frames, WORDS), np.uint64), []
        for steps in range(1, min(max(LENGTHS), frames - 1) + 1):  # Follows the pieces from all frames at once.
            starts = frames - steps
            away, before = corner[:, steps:] - corner[:, :starts], now[:, :starts].copy()
            inside[:, :starts] &= (np.abs(away) <= AROUND).all(-1)
            now[:, :starts] = np.where(inside[:, :starts], (away + AROUND) @ [WIDTH, 1], before)
            moved = np.nonzero(now[:, :starts] != before)
            way = (WAYS == (WINDOW[now[moved]] - WINDOW[before[moved]])[:, None]).all(-1).argmax(1)
            crossed[moved] |= BITS[SIDES[before[moved], way]]
            if steps in LENGTHS:
                episode, frame = at = np.nonzero(inside[:, :starts])
                here, there, zero = positions[at], positions[episode, frame + steps], corner[at].astype(np.float32)
                ends = np.concatenate([here - zero, there - zero], 1) - 0.5
                parts.append((episode * frames + frame, np.full(len(here), steps), ends, now[at], crossed[at]))
        start, steps, ends, last, crossed = (np.concatenate(part) for part in zip(*parts))
        course = numbered([last, *crossed.T])
        # Sorted by the bits of the four numbers in `ends` in turn, the pieces of a course that are alike come together.
        fine = (16 * (ends % 1)).astype(int)
        alike = sum((fine[:, n] >> bit & 1) << 4 * bit + n for bit in range(4) for n in range(4))
        order = np.argsort(course * 2**16 + alike, kind="stable")
        self.start, self.steps, self.ends, course = start[order], steps[order], ends[order], course[order]
        begins = np.unique(course, return_index=True)[1]
        first = np.flatnonzero((np.arange(len(order)) - begins[course]) % BLOCK == 0)
        self.first, self.course = np.append(first, len(order)), course[first]
        self.low, self.high = (extreme.reduceat(self.ends, first).T for extreme in (np.minimum, np.maximum))
        self.shortest = np.minimum.reduceat(self.steps, first)
        self.crossed, self.last = crossed[order[begins]], last[order[begins]]

    def of(self, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,) blocks -> all of their pieces, and which of the N each comes from."""
        first, count = self.first[blocks], self.first[blocks + 1] - self.first[blocks]
        which = np.repeat(np.arange(len(blocks)), count)
        return np.arange(len(which)) + (first - np.cumsum(count) + count)[which], which


def numbered(columns: list[np.ndarray]) -> np.ndarray:
    """K columns of N numbers each -> (N,) a number for each row, the same for equal rows only."""
    result = np.zeros(len(columns[0]), int)
    for column in columns:
        different, which = np.unique(column, return_inverse=True)
        result = np.unique(result * len(different) + which, return_inverse=True)[1]
    return result


class Copy:
    """Copy pieces of the play, as described at the top. A piece costs as much as it would end away from the goal, in
    cells, and the following on top.

    Args:
        pieces: The pieces.
        commit: How many actions of a piece to play before looking again.
        gap: The cost if a piece started one cell away from where the agent is in its cell. At least 1.
        step: The cost of each step that the piece takes.
        seen: The cost of each time that the agent has come into the cell where the piece ends.
        ahead: Aim for the cell this many cells ahead on the shortest way, not for the goal. Then a planner says where
            to go, and the pieces only walk there.
    """

    def __init__(
        self,
        pieces: Pieces,
        commit: int = 3,
        gap: float = 2.0,
        step: float = 0.03,
        seen: float = 2.0,
        ahead: int | None = None,
    ):
        self.pieces, self.commit, self.gap, self.step, self.seen = pieces, commit, gap, step, seen
        self.ahead = ahead

    def start(self, tasks: Tasks) -> None:
        number, self.open = len(tasks.start), tasks.open
        self.closed, self.rows = closed_sides(self.open), np.arange(number)
        # How many actions of its piece each task still plays, the frame of the next one, and how to turn it.
        self.left, self.frame, self.turn = np.zeros((3, number), int)
        self.visits, self.cell = np.zeros((number, tasks.size**2)), np.full(number, -1)

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        cell = tasks.cell
        new = active & (cell != self.cell)
        self.visits[self.rows[new], cell[new]] += 1
        self.cell = cell
        look = np.flatnonzero(active & (self.left == 0))
        if len(look):
            piece, self.turn[look] = self.search(tasks, look, steps_left).T
            self.frame[look] = self.pieces.start[piece]
            self.left[look] = np.minimum(self.pieces.steps[piece], self.commit)
        actions, now = np.zeros((len(active), 2)), np.flatnonzero(active)
        episode, frame = np.divmod(self.frame[now], self.pieces.actions.shape[1] + 1)
        actions[now] = np.einsum("nij,nj->ni", TURNS[self.turn[now]], self.pieces.actions[episode, frame])
        self.frame[now] += 1
        self.left[now] -= 1
        return actions

    def search(self, tasks: Tasks, look: np.ndarray, steps_left: int) -> np.ndarray:
        """(N,) tasks -> (N, 2) the best piece for each, and how to turn it."""
        opened = (tasks.open != self.open).any((1, 2))
        if opened.any():
            self.open = tasks.open
            self.closed[opened] = closed_sides(self.open[opened])
        place, cell = tasks.position[look], tasks.cell[look]
        corner = np.floor(place)
        # Turned back, into the recordings: where the agent is in its cell, the way to the goal, and what it costs to
        # end in each cell of the window.
        at, goal = (np.einsum("tji,nj->nti", TURNS, x) for x in (place - corner - 0.5, self.aim(tasks, look) - place))
        around = np.clip(corner[:, None, None] + WINDOW @ TURNS.swapaxes(1, 2), 0, tasks.size - 1)  # (N, 8, 81, 2)
        extra = self.seen * self.visits[look[:, None, None], cell_at(around, tasks.size)]
        inputs = self.closed[look, cell], *(x.astype(np.float32) for x in (at, goal, extra))
        with ThreadPoolExecutor(THREADS) as pool:  # NumPy does most of the work outside of Python's lock.
            return np.array(list(pool.map(partial(self.best, steps_left), *inputs)))

    def aim(self, tasks: Tasks, look: np.ndarray) -> np.ndarray:
        """(N,) tasks -> (N, 2) where each wants to go."""
        target = tasks.target[look]
        if self.ahead is None:
            return target
        each, open, now, home = np.arange(len(look)), tasks.open[look], tasks.cell[look], cell_at(target, tasks.size)
        far = np.column_stack([distances(open, home), np.full(len(look), np.inf)])  # The last one is beyond the border.
        for _ in range(self.ahead):
            beside = neighbours(tasks.size)[now]
            side = np.where(open[each, now], far[each[:, None], beside], np.inf).argmin(1)
            now = np.where(now == home, now, beside[each, side])
        return np.where((now == home)[:, None], target, middles(tasks.size)[now])

    def best(
        self, left: int, closed: np.ndarray, at: np.ndarray, goal: np.ndarray, extra: np.ndarray
    ) -> tuple[int, int]:
        """The piece that costs a task least, and how to turn it.

        Args:
            left: Steps left.
            closed: (8, WORDS) the closed sides around the agent, as bits. This and the rest come in each of the 8 ways.
            at: (8, 2) where it is in its cell, seen from the middle.
            goal: (8, 2) the way to the goal.
            extra: (8, 81) the cost of ending in each cell of the window.
        """
        pieces, left = self.pieces, max(left, min(LENGTHS))  # A piece need not be played to its end.
        fits = ~(closed[:, None] & pieces.crossed).any(-1)  # (8, K)
        turn, block = np.nonzero(fits[:, pieces.course] & (pieces.shortest <= left))
        extra = extra[turn, pieces.last[pieces.course[block]]]
        # A piece that starts some way off may end closer to the goal, but not by more than that. So no piece of a block
        # costs less than it takes to bring its start to the agent and its end to the goal.
        want = np.concatenate([at, at + goal], 1)[turn].T
        off = np.maximum(pieces.low[:, block] - want, want - pieces.high[:, block]).clip(0)
        least = (self.gap - 1) * length(off[:2]) + length(off[2:]) + self.step * pieces.shortest[block] + extra
        lowest, choice, some = np.inf, (0, 0), np.argpartition(least, min(16, len(least) - 1))[:16]
        for _ in range(2):  # First the most promising blocks, then all that can still win.
            piece, which = pieces.of(block[some])
            way, start, end = turn[some][which], *np.split(pieces.ends[piece].T, 2)
            cost = self.gap * length(start - at[way].T) + length(end - start - goal[way].T)
            cost += self.step * pieces.steps[piece] + extra[some][which]
            cost[pieces.steps[piece] > left] = np.inf
            one = cost.argmin()
            if cost[one] < lowest:
                lowest, choice = cost[one], (piece[one], way[one])
            some = np.flatnonzero(least < lowest + 1e-4)  # With room for rounding.
        return choice


def length(x: np.ndarray) -> np.ndarray:
    """(2, N) -> (N,)"""
    return np.sqrt(x[0] ** 2 + x[1] ** 2)


def copiers(arrays: dict) -> dict[str, Callable[[], object]]:
    """The ways to copy the play by the name used in reports: alone, told which button comes next, and with a planner.
    The last one shows that the pieces are there, and that what the play doesn't give away is the plan."""
    pieces = Pieces(arrays)
    plain, careful, led = (partial(Copy, pieces, **x) for x in ({"seen": 0}, {}, {"seen": 0, "ahead": 2}))
    return {
        "Copying": plain,
        "Copying, and avoiding where it has been": careful,
        "Copying, told the buttons": partial(Told, plain),
        "Copying, and avoiding where it has been, told the buttons": partial(Told, careful),
        "Copying, with a planner that says where to go": partial(Told, led),
    }
