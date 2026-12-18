"""The controls of the search: the true physics in place of a model solve every task, and seen through a stand-in for a
model, they are as good as what it sees."""

from functools import partial

import numpy as np
import pytest
import torch

from doormazes.baselines import controls
from doormazes.baselines.controls import Exact, Searching, Seen, Shown
from doormazes.baselines.frames import Camera
from doormazes.baselines.search import SPEED
from doormazes.baselines.world import STRIDE
from doormazes.grade import task_set
from doormazes.maze import draw_doors, draw_mazes, middles
from doormazes.render import picture
from doormazes.rules import Told
from doormazes.tasks import LEVELS, STEPS, TIME_LIMIT, arrival, sample_tasks


class StandIn(torch.nn.Module):
    """Stands in for a world model: its latent state is where the agent is, read from the red of the frame. Or if it
    doesn't see, always the same place."""

    def __init__(self, sees: bool):
        super().__init__()
        self.sees = sees

    def encode(self, frames):
        red = frames[:, 0] - frames[:, 1]
        across = (torch.arange(64) + 0.5) / 8
        x, y = (red.sum(1) * across).sum(1), (red.sum(2) * across.flip(0)).sum(1)
        return (torch.stack([x, y], 1) / red.sum((1, 2))[:, None])[:, :, None, None].expand(-1, -1, 8, 8)

    def place(self, states):
        return states[:, :, 0, 0] / (STRIDE * SPEED) * self.sees


@pytest.fixture
def stand_in(monkeypatch):
    """Puts a stand-in in the place of every checkpoint."""

    def put(sees: bool) -> None:
        compass = STRIDE * SPEED * torch.eye(3)[:, :2]
        monkeypatch.setattr(controls, "load", lambda path, device: (StandIn(sees), compass, 1.0))

    return put


@pytest.mark.parametrize("level", LEVELS)
def test_perfect_predictions_solve_every_task(level):
    tasks = task_set("dev", level, 5)
    for make in partial(Searching, Exact), partial(Told, partial(Searching, Exact)):
        assert (arrival(tasks, make(), TIME_LIMIT) <= STEPS + 12).all()


def test_the_search_has_to_notice_that_a_door_has_opened(monkeypatch):
    """Otherwise it never goes back to where it has been, so it finds no way on from a button in a dead end."""
    monkeypatch.setattr(Exact, "events", lambda mind, *step: None)
    assert np.isinf(arrival(task_set("dev", "one", 5), Searching(Exact), TIME_LIMIT)).sum() >= 4


def test_perfect_predictions_follow_the_physics_of_the_tasks():
    tasks, every = task_set("dev", "two", 30), np.arange(30)
    tasks.reset()
    mind = Exact(tasks)
    states = mind.now(tasks, every)
    for _ in range(30):
        actions = []
        for _ in range(STRIDE):
            actions.append(tasks.best_actions().astype(np.float32))
            tasks.step(actions[-1], every >= 0)
        states = mind.step(states, torch.from_numpy(np.concatenate(actions, 1)))
        np.testing.assert_array_equal(states.numpy(), mind.now(tasks, every).numpy())
    assert (tasks.scene == 3).all()  # So every task has opened both of its doors on the way.


@pytest.mark.parametrize("sees", [True, False])
def test_seen_through_a_model_the_search_is_as_good_as_what_it_sees(stand_in, sees):
    """If the agent always seems to be at the same place, it seems to be at the goal from the start."""
    stand_in(sees)
    tasks = sample_tasks(3, doors=0, seed=3, steps=12, sight=None)
    solved = np.isfinite(arrival(tasks, Searching(partial(Seen, "B", "cpu")), 18))
    assert solved.all() if sees else not solved.any()


def test_a_model_that_is_told_the_buttons_gets_each_as_its_goal(stand_in):
    stand_in(True)
    tasks = task_set("dev", "two", 6)
    tasks.reset()
    policy = Told(partial(Searching, partial(Shown, "A", "cpu")))
    policy.start(tasks)
    buttons = middles()[tasks.layout.buttons[np.arange(6)[:, None], tasks.order()]]
    for (_, part), there in zip(policy.parts, [*buttons.swapaxes(0, 1), tasks.target]):
        mind = part.searcher.mind
        np.testing.assert_allclose(STRIDE * SPEED * mind.place(mind.goals), there, atol=0.02)


def test_the_camera_draws_like_the_grader():
    rng = np.random.default_rng(2)
    layout, scene = draw_doors(rng, draw_mazes(rng, 20), 2), rng.integers(4, size=20)
    maze, places = rng.integers(20, size=80), rng.uniform(0.3, 7.7, (80, 2))
    drawn = Camera(layout, scene, torch.device("cpu"))(torch.from_numpy(maze), torch.from_numpy(places).float())
    expected = picture(places, layout[maze], scene[maze]).transpose(0, 3, 1, 2)
    assert np.abs(255 * drawn.numpy() - expected).max() <= 1.01
