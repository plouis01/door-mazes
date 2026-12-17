"""The task sets: what every task asks for, and that the shipped files are what their seeds draw."""

from functools import partial

import numpy as np

from doormazes import grade
from doormazes.maze import cell_at, through_doors
from doormazes.rules import Solver, Told, Walker
from doormazes.tasks import LEVELS, STEPS, TIME_LIMIT, TOLERANCE, Judge, arrival, sample_tasks


def test_the_solver_takes_exactly_60_steps_on_every_task():
    for split in grade.SEEDS:
        for level in LEVELS:
            assert (arrival(grade.task_set(split, level), Solver(), TIME_LIMIT) == STEPS).all(), (split, level)


def test_every_door_has_to_be_opened_and_costs_a_detour():
    for level, doors in LEVELS.items():
        tasks = grade.task_set("dev", level)
        start, goal = cell_at(tasks.start), cell_at(tasks.target)
        rows = np.arange(len(tasks))
        for door in range(doors):
            never = through_doors(tasks.layout, goal, never=door)
            assert np.isinf(never[rows, 0, start]).all(), level
        if doors:
            assert (tasks.far[rows, -1, start] < tasks.far[rows, 0, start]).all()  # Shorter if all were open.


def test_a_short_sighted_walker_that_is_told_the_buttons_solves_none():
    for level in LEVELS:
        tasks = grade.task_set("dev", level, 100)
        late = arrival(tasks, Told(partial(Walker, 2)), TIME_LIMIT)
        assert np.isinf(late).all(), level


def test_shipped_sets_are_what_their_seeds_draw():
    """The first tasks of each level; drawing all 400 of two doors takes a few minutes. The mazes come out the same on
    any machine. Starts and goals drawn again on another kind of CPU can differ in their last bits, as they do on Linux
    and Windows on x86, which is why the sets ship as files."""
    for split, seed in grade.SEEDS.items():
        for level, doors in LEVELS.items():
            shipped, fresh = grade.task_set(split, level, 3), sample_tasks(3, doors, seed)
            for part in ("open", "doors", "buttons"):
                assert np.array_equal(getattr(shipped.layout, part), getattr(fresh.layout, part)), (split, level, part)
            for part in ("start", "target"):
                assert np.allclose(getattr(shipped, part), getattr(fresh, part), rtol=0, atol=1e-12), (split, level)


def test_a_task_counts_as_solved_at_the_first_step_near_its_goal_and_stays_solved():
    judge = Judge(np.array([[1.5, 1.5], [4.5, 4.5]]))
    judge.update(np.array([[1.5 + TOLERANCE, 1.5], [4.5, 4.5 + 0.99 * TOLERANCE]]))
    assert judge.solved.tolist() == [False, True] and judge.solved_at.tolist() == [-1, 1]
    judge.update(np.array([[1.5, 1.5], [0.5, 0.5]]))
    assert judge.solved.tolist() == [True, True] and judge.solved_at.tolist() == [2, 1]
