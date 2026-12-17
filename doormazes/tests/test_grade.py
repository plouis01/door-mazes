"""The grader runs a method in its own process, scores it, and handles slow or crashing methods."""

import numpy as np
import pytest

from doormazes import grade, reference
from doormazes.render import picture
from doormazes.rules import Solver
from doormazes.tasks import LEVELS, STEPS, TIME_LIMIT


def test_do_nothing_scores_zero():
    r = grade.run("doormazes.policies.do_nothing", "dev", n=8, device="cpu", time_limit=10)
    assert r["stopped_early"] is None and r["privileged"] == [] and list(r["levels"]) == list(LEVELS)
    for result in r["levels"].values():
        assert result["solved"] == 0.0 and result["outcomes"] == "0" * 8
        assert result["ci95"][0] == 0.0 and result["ci95"][1] > 0.0


def test_the_solver_s_actions_solve_every_task_in_the_grader(tmp_path):
    """The grader's physics, batching and success rule are those of `tasks`: actions recorded from the solver there
    solve every task in exactly 60 steps here."""
    sets = [grade.task_set("dev", level, 6) for level in LEVELS]
    steps = []
    for tasks in sets:
        tasks.reset()
    for _ in range(TIME_LIMIT):
        steps.append(np.concatenate([tasks.best_actions() for tasks in sets]))
        for tasks, part in zip(sets, np.split(steps[-1], 3)):
            tasks.step(part, ~tasks.success())
    np.save(tmp_path / "solver.npy", np.stack(steps))
    r = grade.run("doormazes.tests.policy_replay", "dev", n=6, device="cpu", policy_arg=str(tmp_path / "solver.npy"))
    for result in r["levels"].values():
        assert result["solved"] == 1.0 and result["steps_to_solve_median"] == STEPS


def test_the_reference_solver_solves_everything():
    r = reference.score(Solver, "dev", n=50)
    assert all(result["solved"] == 1.0 for result in r["levels"].values())


def test_the_method_sees_the_start_and_the_goal_on_arrival(tmp_path):
    r = grade.run(
        "doormazes.tests.policy_goal",
        "dev",
        ("two",),
        n=4,
        device="cpu",
        time_limit=1,
        policy_arg=str(tmp_path / "seen.npz"),
    )
    assert r["stopped_early"] is None
    tasks = grade.task_set("dev", "two", 4)
    with np.load(tmp_path / "seen.npz") as seen:
        assert np.array_equal(seen["goal"], picture(tasks.target, tasks.layout, np.full(4, 3)))  # No doors left.
        assert np.array_equal(seen["first"], picture(tasks.start, tasks.layout, np.zeros(4, int)))  # Both closed.


def test_task_sets_are_fixed():
    for split, digest in grade.DIGESTS.items():
        assert grade.digest([grade.task_set(split, level) for level in LEVELS]) == digest, split
    a = grade.digest([grade.task_set("dev", "one", 16)])
    assert a == grade.digest([grade.task_set("dev", "one")[np.arange(16)]])
    assert a != grade.digest([grade.task_set("test", "one", 16)])


def test_peeking_is_flagged():
    r = grade.run("doormazes.tests.policy_peek", "dev", ("none",), n=2, device="cpu", time_limit=2)
    assert "imported doormazes.maze" in r["privileged"]


def test_slow_method_is_stopped_and_counted_unsolved():
    r = grade.run("doormazes.tests.policy_slow", "dev", ("one",), n=8, device="cpu", step_timeout=1.0)
    assert r["levels"]["one"]["solved"] == 0.0 and "over 1.0 s" in r["stopped_early"]


def test_crashing_method_fails_loudly():
    with pytest.raises(RuntimeError, match="boom"):
        grade.run("doormazes.tests.policy_crash", "dev", ("one",), n=8, device="cpu", time_limit=10)


def test_numpy_actions_are_accepted():
    r = grade.run("doormazes.tests.policy_numpy", "dev", ("one",), n=4, device="cpu", time_limit=4)
    assert r["stopped_early"] is None and r["nonfinite_actions"] == 0
