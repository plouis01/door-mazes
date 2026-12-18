"""Shooting with the true physics: it works as soon as its distance knows the maze. So where it fails, the straight line
to the goal is to blame, not the search."""

from functools import partial

import numpy as np

from doormazes.baselines.shooting import Shooting
from doormazes.maze import WAYS, cell_at
from doormazes.tasks import arrival, sample_tasks

LITTLE = {"horizon": 12, "hold": 2, "replan": 6, "samples": 200, "elites": 20}


def through(tasks, which, here):
    """The way that is left through the maze: to the middle of the side that leads on, and 1 for every further cell."""
    cell = cell_at(here)
    cells, middle = tasks.ahead[which, cell], np.floor(here) + 0.5 + 0.5 * WAYS[tasks.onward(which, cell)]
    return cells + np.linalg.norm(here - np.where((cells == 0)[:, None], tasks.target[which], middle), axis=1)


def test_shooting_works_if_its_distance_knows_the_maze():
    tasks = sample_tasks(20, doors=0, seed=3, steps=36, sight=None)
    solved = [
        np.isfinite(arrival(tasks, make(), 54)).sum()
        for make in (partial(Shooting, 0, **LITTLE, cost=through), partial(Shooting, 0, **LITTLE))
    ]
    assert solved[0] >= 16 and solved[1] <= 8, solved


def test_it_plays_the_first_actions_of_its_plan_before_it_plans_again():
    tasks = sample_tasks(3, doors=0, seed=3, steps=36, sight=None)
    tasks.reset()
    shooting, plans = Shooting(0, horizon=12, hold=2, replan=6, samples=20, elites=5, rounds=1), []
    shooting.start(tasks)
    search = shooting.search
    shooting.search = lambda *task: plans.append(search(*task)) or plans[-1]
    played = np.stack([shooting.act(tasks, np.ones(3, bool), 54 - step) for step in range(12)], 1)
    assert len(plans) == 2
    np.testing.assert_array_equal(played, np.concatenate([plan[:, :3].repeat(2, 1) for plan in plans], 1))
