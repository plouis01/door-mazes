"""Copying pieces of the play: against a slow search that tries every piece in every turn, straight from the rules, and
on solutions that were planted."""

from functools import partial

import numpy as np
import pytest
import torch

from doormazes.baselines.copying import AROUND, LENGTHS, TURNS, Copy, Pieces, copiers
from doormazes.grade import task_set
from doormazes.maze import SIZE, WAYS
from doormazes.play import generate
from doormazes.rules import Told
from doormazes.tasks import TIME_LIMIT, arrival, sample_tasks


@pytest.fixture(scope="module")
def arrays():
    return generate()["arrays"]


def closed(open: np.ndarray, side: tuple[int, int]) -> bool:
    """Whether a side is a wall. It is given by its middle, in half cells from the middle of cell (0, 0)."""
    for number, (dx, dy) in enumerate(WAYS):
        x, y = (side[0] - dx) / 2, (side[1] - dy) / 2
        if x == int(x) and y == int(y) and 0 <= x < SIZE and 0 <= y < SIZE:
            return not open[int(x) * SIZE + int(y), number]
    return True  # Beyond the border.


def every_piece(positions: np.ndarray) -> dict:
    """Each recorded piece in each of its 8 turns: {(episode, frame, steps, turn): where it starts in its cell, how far
    it leads, the sides that it crosses and the cell where it ends, seen from the one where it starts}."""
    pieces = {}
    for turn, matrix in enumerate(TURNS):
        paths = positions @ matrix.T
        for episode, start in np.ndindex(positions.shape[:2]):
            path = paths[episode, start:]
            corner = np.floor(path[0]).astype(int)
            cells = [tuple(cell) for cell in (np.floor(path).astype(int) - corner).tolist()]
            for steps in LENGTHS:
                if steps >= len(path) or np.abs(cells[: steps + 1]).max() > AROUND:
                    break
                crossed = {(a[0] + b[0], a[1] + b[1]) for a, b in zip(cells[:steps], cells[1 : steps + 1]) if a != b}
                pieces[episode, start, steps, turn] = (
                    path[0] - corner - 0.5,
                    path[steps] - path[0],
                    crossed,
                    cells[steps],
                )
    return pieces


def test_the_search_finds_the_best_of_all_pieces(arrays):
    """With the doors closed, and again with the doors open. Cells where the agent has been cost more."""
    few = {"position": arrays["position"][:4, :41], "action": arrays["action"][:4, :40]}
    every, pieces = every_piece(few["position"].numpy().astype(float)), Pieces(few)
    assert len(every) == 8 * len(pieces.start)
    tasks, rng = task_set("dev", "two", 6), np.random.default_rng(0)
    tasks.reset()
    for gap, step, scene in ((2.0, 0.03, 0), (1.0, 0.002, 3)):
        copier = Copy(pieces, gap=gap, step=step)
        copier.start(tasks)  # It has seen the doors closed...
        copier.visits[:] = rng.integers(0, 2, copier.visits.shape)
        tasks.scene[:] = scene  # ... and has to notice that they are open.
        for left in (50, 10):
            for task, (piece, turn) in enumerate(copier.search(tasks, np.arange(6), left)):
                place, open, costs = tasks.position[task], tasks.open[task], {}
                cell = np.floor(place).astype(int)
                for key, (offset, way, crossed, end) in every.items():
                    if key[2] <= left and not any(closed(open, tuple(side + 2 * cell)) for side in crossed):
                        cost = np.linalg.norm(place + way - tasks.target[task]) + step * key[2]
                        cost += gap * np.linalg.norm(place - cell - 0.5 - offset)
                        costs[key] = cost + copier.seen * copier.visits[task, (cell + end) @ [SIZE, 1]]
                pick = *divmod(int(pieces.start[piece]), 41), int(pieces.steps[piece]), int(turn)
                assert costs[pick] == pytest.approx(min(costs.values()), abs=1e-5)


def test_planted_solutions_are_found_whichever_way_they_are_turned():
    """Eight tasks, each solved in one recording: the first as it is, the others turned or mirrored."""
    tasks = sample_tasks(8, doors=0, seed=3, steps=12, sight=None)
    tasks.reset()
    positions, actions = [tasks.position], []
    for _ in range(12):
        actions.append(tasks.best_actions())
        tasks.step(actions[-1], np.ones(8, bool))
        positions.append(tasks.position)
    assert tasks.success().all()
    middle = np.full(2, SIZE / 2)
    planted = [(x - middle) @ turn.T + middle for x, turn in zip(np.stack(positions, 1), TURNS)]
    played = [x @ turn.T for x, turn in zip(np.stack(actions, 1), TURNS)]
    arrays = {"position": torch.tensor(np.stack(planted)).float(), "action": torch.tensor(np.stack(played)).float()}
    # At the default costs, a short piece of another recording can be cheaper, though it starts off its place.
    assert (arrival(tasks, Copy(Pieces(arrays), commit=12, gap=10, step=0), 18) == 12).all()


def test_the_pieces_are_there_but_not_the_plan(arrays):
    """Even if it is told which button comes next, copying solves next to nothing. But with a planner that says where
    to go next, the same pieces walk there."""
    made, solved = copiers({name: x[:500] for name, x in arrays.items()}), {}
    for name in (
        "Copying, and avoiding where it has been, told the buttons",
        "Copying, with a planner that says where to go",
    ):
        solved[name] = np.isfinite(arrival(task_set("dev", "two", 12), made[name](), TIME_LIMIT)).sum()
    alone, led = solved.values()
    assert alone <= 4 and led >= 11, solved


def test_a_planner_leads_through_doors_by_way_of_the_buttons(arrays):
    """Told to go to a button, it heads for the second cell from here on the shortest way there."""
    tasks = task_set("dev", "one", 30)
    policy = Told(partial(Copy, Pieces({k: x[:200] for k, x in arrays.items()}), seen=0, ahead=2))
    tasks.reset()
    policy.start(tasks)
    view, copier = policy.parts[0]
    there = copier.aim(view, np.arange(30))
    beside = np.abs(np.floor(there) - np.floor(tasks.start)).sum(1)
    assert (beside <= 2).all() and (beside > 0).all()
    assert (np.linalg.norm(there - tasks.start, axis=1) > 0.5).all()
