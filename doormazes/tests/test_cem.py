"""LeWM's planner, where it is known what it has to plan."""

import numpy as np
import torch

from doormazes import grade
from doormazes.baselines.cem import CEM, MEAN, UNIT, make_policy
from doormazes.baselines.search import SPEED, PlanPolicy, recall
from doormazes.baselines.world import Shape, World, save
from doormazes.maze import cell_at, middles
from doormazes.play import generate
from doormazes.render import picture
from doormazes.tasks import Tasks, through_doors


class Open:
    """Stands in for a world model: an agent on an open floor. A latent state is its place, in cells, and so are the
    images. Like the world, it clips actions that are too fast."""

    def start(self, goal_images, together):
        self.goals = self.see(goal_images)

    def see(self, images):
        return images.float()

    def step(self, states, actions):
        return states + SPEED * actions.clamp(-1, 1).view(-1, 2, 2).sum(1)


def test_it_draws_in_units_of_the_play():
    actions = generate()["arrays"]["action"].double().flatten(0, 1)
    torch.testing.assert_close(actions.mean(0), torch.tensor(MEAN).double(), atol=1e-4, rtol=0)
    torch.testing.assert_close(actions.std(0), torch.tensor(UNIT).double(), atol=1e-4, rtol=0)


def test_it_plans_like_the_original():
    """Number for number what stable-worldmodel 0.0.5 plans with LeWM's settings, if its loop is written out plainly: a
    task at a time, in 5 blocks of 5 steps, in units of the recorded actions."""
    starts, goals = torch.tensor([[1.0, 2.0], [6.0, 5.0]]), torch.tensor([[3.0, 2.5], [1.5, 7.0]])
    planner = CEM(Open(), together=1)
    planner.start(goals)
    plans = [planner.search(torch.tensor([task]), starts[task : task + 1])[0] for task in range(2)]

    rng, mean_action, unit = torch.Generator().manual_seed(0), torch.tensor(MEAN), torch.tensor(UNIT)
    for start, goal, plan in zip(starts, goals, plans):
        mean, var = torch.zeros(5, 10), torch.ones(5, 10)
        for _ in range(30):
            candidates = torch.randn(300, 5, 10, generator=rng) * var + mean
            candidates[0] = mean
            here = start.expand(300, 2)
            for block in candidates.unbind(1):
                for action in block.view(300, 5, 2).unbind(1):
                    here = here + SPEED * (mean_action + unit * action).clamp(-1, 1)
            elites = candidates[(here - goal).square().sum(1).topk(30, largest=False).indices]
            mean, var = elites.mean(0), elites.std(0)
        played = (mean_action + unit * mean.view(25, 2)).clamp(-1, 1)
        torch.testing.assert_close(plan, played, atol=1e-4, rtol=0)
        # Nothing is in the way here, so the plan leads to the goal. Not quite, because it is the mean of sequences that
        # go too fast in places, where the world clips them.
        assert (start + SPEED * plan.sum(0) - goal).norm() < SPEED


def test_it_plays_a_whole_plan_before_it_plans_again():
    """So it notices only after 25 steps that the agent isn't where it was meant to be."""
    rng = torch.Generator().manual_seed(0)
    starts, way = torch.rand(7, 2, generator=rng) * 8, torch.rand(7, 2, generator=rng) * 6 - 3
    goals = starts + way
    policy = PlanPolicy(7, CEM(Open(), samples=60, elites=10, rounds=8, together=3))
    policy.reset(goals)
    first = [policy.act(starts if step == 0 else goals) for step in range(25)]
    assert np.abs(SPEED * np.sum(first, 0) - way.numpy()).max() < 0.5
    again = [policy.act(goals) for _ in range(25)]  # It is at the goal by now, so the next plan stays there.
    assert np.abs(SPEED * np.sum(again, 0)).max() < 0.5
    policy.reset(goals)
    np.testing.assert_array_equal(policy.act(starts), first[0])  # Every run draws the same sequences.


def test_it_reaches_goals_nearby():
    """With B, goals 2 cells from the start. So what keeps it from those of the benchmark is how far away they are."""
    tasks = grade.task_set("dev", "none", 2)
    way = through_doors(tasks.layout, cell_at(tasks.start, tasks.size))[:, 0, :-1]  # From each cell to the start.
    tasks = Tasks(tasks.layout, tasks.start, middles()[(way == 2).argmax(1)])
    tasks.reset()
    policy = make_policy(2, "cpu", "B")
    policy.reset(torch.from_numpy(grade.goal_images(tasks)))
    solved = tasks.success()
    assert not solved.any()
    for _ in range(25):
        images = torch.from_numpy(picture(tasks.position, tasks.layout, tasks.scene))
        tasks.step(policy.act(images), ~solved)
        solved |= tasks.success()
    assert solved.all()


def test_far_from_a_goal_all_places_look_alike():
    """So from afar it can't tell which way leads closer. To B, places 3 to 8 cells from a goal are about equally unlike
    it."""
    tasks, mind = grade.task_set("dev", "none", 30), recall("B", "cpu")
    maze, places = np.repeat(np.arange(30), 64), np.tile(middles(), (30, 1))
    pictures = torch.from_numpy(picture(places, tasks.layout[maze], np.zeros(len(maze), int)))
    with torch.no_grad():
        goals = mind.see(torch.from_numpy(grade.goal_images(tasks)))[torch.from_numpy(maze)]
        states = torch.cat([mind.see(some) for some in pictures.split(256)])
    unlike = (states - goals).flatten(1).square().sum(1).numpy()
    far = np.linalg.norm(places - tasks.target[maze], axis=1).round()  # In cells.
    typical = np.array([np.median(unlike[far == cells]) for cells in range(9)])
    assert typical[0] < 0.2 * typical[3]
    assert typical[3:].max() < 1.15 * typical[3:].min()


def test_it_plans_through_the_grader_without_peeking(tmp_path):
    path = str(tmp_path / "small.npz")  # A tiny model that has learned nothing. The real ones take much longer.
    save(path, World(Shape(channels=2, encoder=4, predictor=4, blocks=1)), torch.zeros(3, 2), 1.0)
    r = grade.run(
        "doormazes.baselines.cem", levels=("none",), n=2, device="cpu", time_limit=1, policy_arg=path, step_timeout=600
    )
    assert r["privileged"] == [] and r["stopped_early"] is None and r["nonfinite_actions"] == 0
