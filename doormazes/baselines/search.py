"""The search that plans with a world model, as a policy for the grader.

It needs no distance to the goal. It imagines where the agent could go from here, and from there, and so on, until it
has imagined being at the goal, then plays the first 12 steps of that way and searches again. All it gets is images.

    python -m doormazes.grade --policy doormazes.baselines.search --policy-arg B --split dev \\
        --step-timeout 3600 --trained-on "play 400k" --planner "breadth-first search over imagined cells"

`--policy-arg` is one of the models of the results, A, A-draws or B, or the path of another checkpoint like theirs.
Besides its weights, a checkpoint holds two things that were found from the play after training, without true
positions: a compass, which turns the model's own frame of reference into cells of its map, fitted to where the map
changes most from one frame to the next, and how much a place far from the agent has to change for the search to notice,
a quarter of what is usual in the thousandth of the play's steps in which the image changes most.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import Tensor

from .world import PART, SIZE, STRIDE, World, in_parts, load

SPEED = 0.25  # How far an action of 1 moves the agent along an axis in a step of the world, in cells, as the rules say.
MOST = 8000  # States that the search may imagine per task. With doors, it may visit each square again in other worlds.
BELIEVE = 1, 0.0  # The doubts of a mind that believes every step it imagines (see `Searcher`).
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")

# What `Searcher` tries from every state: a step of the model at full speed, in 8 directions.
MOVES = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y], float)


def places(device: torch.device) -> Tensor:
    """(8, 8, 2) the middle of each place of a map, in cells. The first row is the top of the maze."""
    rows, columns = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    return torch.stack([columns, SIZE - 1 - rows], -1).float().to(device) + 0.5


class Mind:
    """Imagines with the world model, and notices if something changes far from the agent. Only a model with a second
    predictor can say so. The search listens to that one alone, because deep in imagination, the first one sometimes
    garbles a place far away.

    Args:
        world: The model, whose latent states are maps.
        compass: (3, 2) how to turn `World.place` into a place on the map, in cells.
        enough: How much the place that changes most has to change to count.
        reach: How many cells from the agent a place has to be, along one of the axes, to count as far.
    """

    # How many steps have to agree, and what share of all, that one can go through a side of a cell, and that something
    # has changed. Chosen on tasks of seed 100. A true press is often imagined only in some of the steps into a button's
    # cell, and a false alarm opens a door as well. With 2 and 40%, B solved 34 of 40 with one door and 16 of 40 with
    # two. With 1 and 0%, it solved 8 of 40 with one. With 2 and 20%, and with 2 and 60%, it solved fewer than with 40%.
    passing = changing = 2, 0.4

    def __init__(self, world: World, compass: Tensor, enough: float, reach: float = 2.0):
        self.world, self.compass, self.enough, self.reach = world, compass, enough, reach
        self.device = compass.device

    def see(self, images: Tensor) -> Tensor:
        """(N, 64, 64, 3) uint8 images -> (N, C, 8, 8) their latent states."""
        frames = images.permute(0, 3, 1, 2).contiguous().to(self.device, torch.float32) / 255
        return in_parts(self.world.encode, frames)

    def start(self, goal_images: Tensor, together: int) -> None:
        """Sees the goals, as many at a time as the search takes tasks."""
        self.goals = torch.cat([self.see(part) for part in goal_images.split(together)])

    def step(self, states: Tensor, actions: Tensor) -> Tensor:
        """(N, C, 8, 8) states and the (N, 4) next two actions -> the states after them."""
        return in_parts(self.world.predict, states, actions)

    def place(self, states: Tensor) -> Tensor:
        """(N, 2) where the agent is, in steps of the model at full speed. The model has learned it from the actions."""
        return in_parts(self.world.place, states)

    def chart(self, places: np.ndarray) -> np.ndarray:
        """(N, 2) places as `place` gives them -> (N, 2) the same on the map, in cells."""
        turn, shift = np.split(self.compass.cpu().numpy(), [2])
        return places @ turn + shift

    def on_map(self, states: Tensor) -> Tensor:
        """(N, C, 8, 8) latent states -> (N, 2) where the agent is on the map, in cells, as far as the model knows."""
        place = in_parts(self.world.place, states)
        return torch.column_stack([place, torch.ones(len(place), device=self.device)]) @ self.compass

    def events(self, before: Tensor, after: Tensor, actions: Tensor) -> np.ndarray | None:
        """(N, C, 8, 8) the states before and after a step, and its (N, 4) two actions -> (N, 5): where something has
        changed far from the agent, or -1 if nothing has, and where the agent is after the step, each as a cell (x, y),
        and 1 if the step has come into that cell, or 0. None for a model without a second predictor."""
        if not self.world.shape.across:
            return None
        return self.counted(in_parts(self.world.further, before, actions), before, after)

    def counted(self, change: Tensor, before: Tensor, after: Tensor) -> np.ndarray:
        """(N, C, 8, 8) how latent states change, and what they are before and after that -> as in `events`."""
        most, cells = self.far_change(change, after)
        agent, was = (self.on_map(x).clamp(0, SIZE - 1e-3).floor() for x in (after, before))
        cells[most <= self.enough, :2] = -1
        return torch.cat([cells, (agent != was).any(1, keepdim=True)], 1).cpu().numpy().astype(int)

    def far_change(self, change: Tensor, after: Tensor) -> tuple[Tensor, Tensor]:
        """The change and the states after it -> (N,) how much the place changes that changes most, of those far from
        the agent then, and (N, 4) which cell this is and which the agent is in."""
        agent = self.on_map(after)
        far = (places(self.device) - agent[:, None, None]).abs().amax(-1) >= self.reach
        most, at = (change.square().mean(1) * far).flatten(1).max(1)
        return most, torch.cat([places(self.device).flatten(0, 1)[at], agent.clamp(0, SIZE - 1e-3)], 1).floor()


class Searcher:
    """Imagines every place that the agent can get to, the nearest first, until one of them is the goal.

    It starts with the state now. Again and again, it tries all `MOVES` from the states that it found last, and keeps
    one state for each square that none has been in before. So it finds a way with the fewest moves, as far as the model
    is right. If it does not find the goal, it goes where it has been closest to it.

    If it imagines that something changes far from the agent, it counts all that follows as another world, and may visit
    every square again there. Two worlds are the same if the same things have changed in them, in whatever order.

    It tries so many steps that it finds every leak: if a model lets one step in thirty through a closed door, the
    search finds a way there. So a model can have doubts: how many steps have to agree, and what share of those tried
    in the same place, before the search believes that one can go through a side of a cell (`passing`), or that
    something has changed (`changing`). It drops the steps that it does not believe.

    Args:
        mind: What it imagines with, and what says where the agent is in a state.
        square: The side of the squares, in steps of the model at full speed, each half a cell long.
        near: How close to the goal it has to get, in the same unit.
        depth: The most moves ahead that it looks.
        most: With this many states, it stops to look for more. The agent fits into about 560 squares of a maze.
        replan: Steps to play before it searches again.
        together: Tasks to search for at a time.
    """

    def __init__(
        self,
        mind: Mind,
        square: float = 0.5,
        near: float = 0.6,
        depth: int = 60,
        most: int = MOST,
        replan: int = 12,
        together: int = 20,
    ):
        self.mind, self.square, self.near, self.depth, self.most = mind, square, near, depth, most
        self.replan, self.together = replan, together

    def start(self, goal_images: Tensor) -> None:
        self.mind.start(goal_images, self.together)

    def tensor(self, x: np.ndarray) -> Tensor:
        return torch.tensor(x, dtype=torch.float32 if x.dtype.kind == "f" else torch.long, device=self.mind.device)

    def search(self, tasks: Tensor, states: Tensor) -> Tensor:
        """(N,) tasks and their states now -> (N, replan, 2) the actions to play next."""
        tensor, number, moves = self.tensor, len(tasks), self.tensor(MOVES).repeat(1, STRIDE)
        goals = self.mind.place(self.mind.goals[tasks]).cpu().numpy()
        place = self.mind.place(states).cpu().numpy()
        # All states found so far: the task of each, the state before it, the move between the two, and how far from the
        # goal it is.
        task, before, move = np.arange(number), np.full(number, -1), np.full(number, -1)
        gap, where = np.linalg.norm(place - goals, axis=1), place
        world, worlds = np.zeros(number, int), [[frozenset()] for _ in range(number)]  # Which each state is in.
        tally: dict[int, list[int]] = {}  # For each thing to doubt, how many steps have tried it, and how many agree.
        last, seen = np.arange(number), self.squares(task, place, world)  # The states found last, the squares visited.
        for _ in range(self.depth):
            done = (np.bincount(task, gap < self.near) > 0) | (np.bincount(task) >= self.most)
            going = ~done[task[last]]
            last, states, found = last[going], states[tensor(np.flatnonzero(going))], []
            if not len(last):
                break
            tries = np.stack([x.ravel() for x in np.mgrid[: len(MOVES), : len(last)]])
            first_new = len(task)
            for by, at in np.array_split(tries, np.arange(PART, tries.shape[1], PART), axis=1):
                here, tried = states[tensor(at)], moves[tensor(by)]
                new = self.mind.step(here, tried)
                place = self.mind.place(new).cpu().numpy()
                events, old = self.mind.events(here, new, tried), last[at]
                there = self.enter(worlds, tally, task[old], world[old], events)
                square = self.squares(task[old], place, there)
                dropped = (there < 0) | ~self.through(tally, task[old], world[old], where[old], place, MOVES[by])
                square[dropped] = seen[0]  # As if it had been there already.
                first = np.sort(np.unique(square, return_index=True)[1])
                first = first[~np.isin(square[first], seen)]
                seen, found = np.concatenate([seen, square[first]]), [*found, new[tensor(first)]]
                before, move = np.concatenate([before, last[at[first]]]), np.concatenate([move, by[first]])
                task, world = np.concatenate([task, task[last[at[first]]]]), np.concatenate([world, there[first]])
                away = np.linalg.norm(place[first] - goals[task[len(gap) :]], axis=1)
                gap, where = np.concatenate([gap, away]), np.concatenate([where, place[first]])
            last, states = np.arange(first_new, len(task)), torch.cat(found)
        plans = np.zeros((number, self.replan, 2))
        for each in range(number):
            mine, way = np.flatnonzero(task == each), []
            state = mine[gap[mine].argmin()]
            while before[state] >= 0:
                way.append(MOVES[move[state]])
                state = before[state]
            way = np.repeat(np.reshape(way[::-1], (-1, 2)), STRIDE, 0)[: self.replan]
            plans[each, : len(way)] = way
        return torch.tensor(plans)

    def squares(self, task: np.ndarray, place: np.ndarray, world: np.ndarray) -> np.ndarray:
        """(N,) tasks, (N, 2) places in them and (N,) the world of each -> (N,) numbers, the same for places in one
        square of one world of one task."""
        x, y = np.clip(np.floor(place / self.square), -500, 499).astype(int).T + 500
        return ((world * 1000 + task) * 1000 + x) * 1000 + y

    def enter(
        self, worlds: list, tally: dict, task: np.ndarray, world: np.ndarray, events: np.ndarray | None
    ) -> np.ndarray:
        """(N,) the world that each step leads to, from one of the (N,) `world` of a task, or -1 if it is not believed.
        `worlds` lists for each task what has changed in each of its worlds, and grows. Changes next to each other, with
        the agent next to where it was, are the same. `tally` grows as well, see above. A change is only believed in a
        step that comes into a cell."""
        if events is None:
            return world
        cell = (world * 1000 + task) * 1000 + events[:, 2] * 8 + events[:, 3]
        alarm, came = events[:, 0] >= 0, events[:, 4] > 0
        agreed = self.agreed(tally, cell, came, alarm & came, self.mind.changing)
        world = np.where(alarm & ~agreed, -1, world)
        for step in np.flatnonzero(agreed):
            mine, event = worlds[task[step]], tuple(events[step, :4])
            known = [x for things in mine for x in things if np.abs(np.subtract(x, event)).max() <= 1]
            things = mine[world[step]] | {known[0] if known else event}
            if things not in mine:
                mine.append(things)
            world[step] = mine.index(things)
        return world

    def through(
        self, tally: dict, task: np.ndarray, world: np.ndarray, was: np.ndarray, now: np.ndarray, moves: np.ndarray
    ) -> np.ndarray:
        """(N,) bool, whether to believe each step, from one of the (N, 2) places `was` to another. It is if it stays in
        its cell, or leaves it through sides that enough others went through as well."""
        result = np.ones(len(task), bool)
        if self.mind.passing == BELIEVE:
            return result
        was, now = self.mind.chart(was), self.mind.chart(now)
        want, cell = was + moves * STRIDE * SPEED, np.floor(was).astype(int).clip(0, SIZE - 1) @ [SIZE, 1]
        for axis in (0, 1):
            left = np.floor(now[:, axis]) - np.floor(was[:, axis])  # -1, 0 or 1
            tried = np.floor(want[:, axis]) - np.floor(was[:, axis])
            way = np.sign(np.where(left != 0, left, tried)).astype(int)
            side = ((world * 1000 + task) * 1000 + cell) * 4 + 2 * axis + (way > 0)
            result &= (left == 0) | self.agreed(tally, -1 - side, way != 0, left != 0, self.mind.passing)  # Not a cell.
        return result

    def agreed(
        self, tally: dict, key: np.ndarray, counts: np.ndarray, yes: np.ndarray, doubt: tuple[int, float]
    ) -> np.ndarray:
        """(N,) bool, the steps that say yes to something, if enough of all that were asked the same agree: at least
        `doubt[0]`, and at least the share `doubt[1]`. (N,) `key` is what they were asked, and (N,) `counts` whether
        their answer counts."""
        different, which = np.unique(key[counts], return_inverse=True)
        steps, agree = np.bincount(which), np.bincount(which, yes[counts]).astype(int)
        for one, *new in zip(different.tolist(), steps.tolist(), agree.tolist()):
            tally[one] = [a + b for a, b in zip(tally.get(one, (0, 0)), new)]
        (least, share), result = doubt, yes.copy()
        for step in np.flatnonzero(yes if doubt != BELIEVE else np.zeros(0, bool)):
            number, agree = tally.get(int(key[step]), (0, 0))
            result[step] = agree >= least and agree >= share * number
        return result


class PlanPolicy:
    """Plans for every task every `replan` steps, `together` tasks at a time, and plays the plan until then. It can't
    tell which tasks are solved, so it plans for all of them. The planner is a `Searcher`, or LeWM's in `cem.py`."""

    def __init__(self, n_envs: int, planner):
        self.planner, self.n = planner, n_envs

    @torch.no_grad()
    def reset(self, goal_images: Tensor) -> None:
        self.planner.start(goal_images)
        self.played, self.plan = 0, np.zeros((self.n, self.planner.replan, 2))

    @torch.no_grad()
    def act(self, images: Tensor) -> np.ndarray:
        planner = self.planner
        if self.played % planner.replan == 0:
            tasks = torch.arange(self.n)
            for some in tasks.split(planner.together):
                states = planner.mind.see(images[some])
                self.plan[some.numpy()] = planner.search(some.to(states.device), states).cpu().numpy()
        self.played += 1
        return self.plan[:, (self.played - 1) % planner.replan].copy()


def checkpoint(name: str) -> str:
    """The path of a checkpoint. `name` is A, A-draws or B, the models of the results, or a path already."""
    return name if os.path.exists(name) else os.path.join(WEIGHTS, f"{name}.npz")


def recall(name: str, device: str) -> Mind:
    """A world model ready to imagine with. `name` is as in `checkpoint`."""
    return Mind(*load(checkpoint(name), torch.device(device)))


def make_policy(n_envs: int, device: str, arg: str = "B") -> PlanPolicy:
    """`arg` is A, A-draws or B, the models of the results, or the path of a checkpoint."""
    return PlanPolicy(n_envs, Searcher(recall(arg, device)))
