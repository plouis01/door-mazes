"""Policies with the true state: the solver, and hand-written rules that show what a task takes.

They are not methods. They read the agent's true position and the true walls, and run in the grader's process through
`reference.py`. The solver knows the whole maze and its doors. The rules know only the walls that they have come across
on their way, and some of them are told which button comes next: someone has planned the order of the buttons for them.

All but `Held` decide once per cell by which side to leave it, go there at full speed, and head for the goal once they
are in its cell. A policy here has `start(tasks)` and `act(tasks, active, steps_left)`, where `tasks` is a `Tasks`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .maze import cell_at, distances, leave, middles, neighbours

if TYPE_CHECKING:
    from .tasks import Tasks


class Solver:
    """Follow the shortest way to the goal, by way of the buttons that it takes. It knows the maze and its doors."""

    def start(self, tasks: Tasks) -> None:
        pass

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        return tasks.best_actions()


class Rule:
    """Picks a side to leave each cell by, with `choose`, whenever the agent enters a cell."""

    def start(self, tasks: Tasks) -> None:
        number, self.tasks = len(tasks.start), tasks
        self.rows, self.cell, self.side = np.arange(number), np.full(number, -1), np.zeros(number, int)
        self.beside = neighbours(tasks.size)
        cells = np.stack(np.divmod(np.arange(tasks.size**2), tasks.size), -1) + 0.5
        gaps = np.linalg.norm(cells - tasks.target[:, None], axis=-1)  # (B, C) from the middle of each cell.
        self.gap = np.append(gaps, np.full((number, 1), np.inf), 1)  # The last column is beyond the border.

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        cell = tasks.cell
        new = active & (cell != self.cell)
        if new.any():
            open = tasks.open[self.rows, cell]  # (B, 4)
            gaps = np.where(open, self.gap[self.rows[:, None], self.beside[cell]], np.inf)
            side = self.choose(cell, open, gaps, self.cell < 0, new)
            self.side, self.cell = np.where(new, side, self.side), np.where(new, cell, self.cell)
        return tasks.leave(self.side)

    def choose(
        self, cell: np.ndarray, open: np.ndarray, gaps: np.ndarray, first: np.ndarray, new: np.ndarray
    ) -> np.ndarray:
        """(B,) the side to leave by.

        Args:
            cell: (B,) the cell that the agent is in. It came by side `self.side` of the cell before.
            open: (B, 4) bool, the open sides of the cell. A closed door is a wall.
            gaps: (B, 4) the straight-line distance from the cell beyond each side to the goal, infinite behind walls.
            first: (B,) bool, tasks that have just begun.
            new: (B,) bool, tasks that have to choose. The answer for the others is ignored.
        """
        raise NotImplementedError


class Greedy(Rule):
    """Always go to the open neighbour that is nearest to the goal, as the crow flies."""

    def choose(self, cell, open, gaps, first, new):
        return gaps.argmin(1)


class Wall(Rule):
    """Keep one hand on a wall: the left hand with `hand` = 1, the right hand with -1. Starts off towards the goal."""

    def __init__(self, hand: int):
        self.hand = hand

    def choose(self, cell, open, gaps, first, new):
        return np.where(first, gaps.argmin(1), self.follow(open, self.side))

    def follow(self, open: np.ndarray, heading: np.ndarray, order: tuple[int, ...] = (1, 0, -1, 2)) -> np.ndarray:
        """The first open side in this order: that of the hand, ahead, the other one, back."""
        sides = (heading[:, None] + self.hand * np.array(order)) % 4
        return sides[self.rows, open[self.rows[:, None], sides].argmax(1)]


class Bug(Wall):
    """Go greedily as long as that leads closer to the goal than ever before. If not, follow the wall until it does."""

    def start(self, tasks):
        super().start(tasks)
        self.closest, self.following = np.full(len(self.rows), np.inf), np.zeros(len(self.rows), bool)

    def choose(self, cell, open, gaps, first, new):
        closest = np.minimum(self.closest, self.gap[self.rows, cell])
        free = gaps.min(1) < closest
        # Blocked: turn away from the side that leads to the goal, so that its wall is on the hand's side.
        wanted = self.gap[self.rows[:, None], self.beside[cell]].argmin(1)
        turn = self.follow(open, wanted, (0, -1, 2, 1))
        side = np.where(free, gaps.argmin(1), np.where(self.following, self.follow(open, self.side), turn))
        self.closest, self.following = np.where(new, closest, self.closest), np.where(new, ~free, self.following)
        return side


class Explorer(Rule):
    """Search on foot, depth first: go to a neighbour where it has not been, or back the way it came if there is none.

    Args:
        order: Which new neighbour to try first: the one "nearest" to the goal, the "farthest", or any at "random".
        seed: For "random".
    """

    def __init__(self, order: str = "nearest", seed: int = 0):
        self.order, self.seed = order, seed

    def start(self, tasks):
        super().start(tasks)
        self.seen, self.back = np.zeros(self.gap.shape, bool), np.zeros(self.gap.shape, int)
        self.rng = np.random.default_rng([self.seed, 4])

    def choose(self, cell, open, gaps, first, new):
        fresh = new & ~self.seen[self.rows, cell]
        self.back[self.rows[fresh], cell[fresh]] = (self.side[fresh] + 2) % 4  # Where it first came from.
        self.seen[self.rows[new], cell[new]] = True
        unseen = open & ~self.seen[self.rows[:, None], self.beside[cell]]
        rank = {"nearest": -gaps, "farthest": gaps, "random": self.rng.random(gaps.shape)}[self.order]
        return np.where(unseen.any(1), np.where(unseen, rank, -np.inf).argmax(1), self.back[self.rows, cell])


class Walker(Rule):
    """Draw a map on the way, and always take the shortest way to the goal on it, as if there were no walls but those
    that it has seen. From each cell, it sees the walls of all cells up to `sight` cells away along open sides.

    With `sight` = 0 it has no foresight, only a perfect memory. With enough, it is the solver. So it shows how far
    ahead one has to look. The tasks are those that it does not solve with a sight of 2.

    Args:
        sight: How many cells ahead it sees.
        against: The forks, counted from 1 on its way, where it takes the second best way instead.
    """

    def __init__(self, sight: int = 0, against: tuple[int, ...] = ()):
        self.sight, self.against = sight, against

    def start(self, tasks):
        super().start(tasks)
        self.known = np.zeros(self.gap.shape, bool)  # (B, C + 1) cells whose walls it has seen.
        self.goal, self.forks = cell_at(tasks.target, tasks.size), np.zeros(len(self.rows), int)

    def choose(self, cell, open, gaps, first, new):
        seen = np.zeros_like(self.known)
        seen[self.rows[new], cell[new]] = True
        for _ in range(self.sight):
            seen[:, :-1] |= (self.tasks.open & seen[:, self.beside]).any(-1)
        self.known |= seen
        known = self.known[:, :-1, None] | self.known[:, self.beside]  # (B, C, 4) a wall has two sides.
        believed = np.where(known, self.tasks.open, self.beside < self.tasks.size**2)
        far = np.full(self.gap.shape, np.inf)
        far[new, :-1] = distances(believed[new], self.goal[new])
        # Of equally short ways, take the one that begins nearest to the goal.
        ways = np.where(open, far[self.rows[:, None], self.beside[cell]] + 1e-3 * np.where(open, gaps, 0), np.inf)
        best = ways.argmin(1)
        back = np.where(first, best, (self.side + 2) % 4)
        ways[self.rows, best] = ways[self.rows, back] = np.inf
        fork = new & np.isfinite(ways.min(1)) & (first | (best != back))
        self.forks += fork
        return np.where(fork & np.isin(self.forks, self.against), ways.argmin(1), best)


class Held:
    """Random actions, each held for 1 to `hold` steps, as in the play."""

    def __init__(self, seed: int = 0, hold: int = 8):
        self.seed, self.hold = seed, hold

    def start(self, tasks: Tasks) -> None:
        self.rng = np.random.default_rng([self.seed, 3])
        self.action, self.left = np.zeros_like(tasks.start), np.zeros(len(tasks.start), int)

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        new = self.left == 0
        self.action[new] = self.rng.uniform(-1, 1, (new.sum(), 2))
        self.left[new] = self.rng.integers(1, self.hold + 1, new.sum())
        self.left -= 1
        return self.action.copy()


class Toward:
    """The tasks with other places to go to, for policies that head for the goal. All else is as there.

    Args:
        tasks: The tasks.
        target: (B, 2) the places.
    """

    def __init__(self, tasks: Tasks, target: np.ndarray):
        self.tasks, self.target = tasks, target

    def __getattr__(self, name: str) -> object:
        return getattr(self.tasks, name)

    def leave(self, side: np.ndarray) -> np.ndarray:
        return leave(self.tasks.position, self.target, side, self.tasks.size)


class Told:
    """A policy that heads for the goal, but is told to go to the buttons first, one after the other.

    Args:
        make: Makes the policy. Every part of the way gets a new one.
        order: In which order to go to the buttons: the "best" one, which the solver takes, or the one "nearest" to the
            start first, as the crow flies.
    """

    def __init__(self, make: Callable[[], Rule], order: str = "best"):
        self.make, self.by = make, order

    def start(self, tasks: Tasks) -> None:
        places = middles(tasks.size)[tasks.layout.buttons]  # (B, D, 2)
        away = np.linalg.norm(places - tasks.start[:, None], axis=-1)
        self.order = tasks.order() if self.by == "best" else away.argsort(1)
        self.parts = []
        for target in [*places[tasks.rows[:, None], self.order].swapaxes(0, 1), tasks.target]:
            policy = self.make()
            self.parts.append((Toward(tasks, target), policy))
            policy.start(self.parts[-1][0])

    def act(self, tasks: Tasks, active: np.ndarray, steps_left: int) -> np.ndarray:
        left = np.column_stack([~tasks.scene[:, None] >> self.order & 1, np.ones(len(active), int)])
        now, actions = left.argmax(1), np.zeros_like(tasks.start)
        for part, (view, policy) in enumerate(self.parts):
            mine = active & (now == part)
            if mine.any():
                actions[mine] = policy.act(view, mine, steps_left)[mine]
        return actions


def rules(seed: int = 0) -> dict[str, Callable[[], object]]:
    """The hand-written rules by the name used in reports, alone and told which button comes next. `seed` is for the
    random actions."""
    alone = {
        "Greedy, cell by cell": Greedy,
        "Follow the left wall": partial(Wall, 1),
        "Follow the right wall": partial(Wall, -1),
        "Greedy, else follow the left wall": partial(Bug, 1),
        "Greedy, else follow the right wall": partial(Bug, -1),
        "Explore with memory, nearest first": partial(Explorer, "nearest"),
        "Explore with memory, farthest first": partial(Explorer, "farthest"),
        "Explore with memory, at random": partial(Explorer, "random"),
    }
    told = {f"{name}, told the buttons": partial(Told, make) for name, make in alone.items()}
    return {"Random actions, held as in the play": partial(Held, seed, 8), **alone, **told}
