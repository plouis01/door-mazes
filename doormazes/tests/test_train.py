"""The training of the world models: what they are shown, what is practised, and what changes in a model."""

import sys
from functools import partial
from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from doormazes.baselines import second, train
from doormazes.baselines.copying import TURNS
from doormazes.baselines.frames import Frames
from doormazes.baselines.learner import LOOKS, Learner, grown, losses
from doormazes.baselines.second import LEAD, foresight, led, missed, rare_steps, rare_turned, steps_to_practise
from doormazes.baselines.train import find_compass, keep_track
from doormazes.baselines.world import STRIDE, Shape, load
from doormazes.maze import SIZE, WAYS, Layout, cell_at, middles, move
from doormazes.play import generate, maze_of
from doormazes.render import picture

CPU, SMALL = torch.device("cpu"), Shape(channels=8, encoder=16, predictor=16)


@pytest.fixture(scope="module")
def play():
    """The first 400 episodes of the play."""
    return generate(400)["arrays"]


def part(play: dict, episodes: int) -> Frames:
    return Frames({name: x[:episodes] for name, x in play.items()}, CPU)


def turned(layout: Layout, turn: np.ndarray) -> Layout:
    """Mazes with their doors and buttons, turned or mirrored about their middle."""
    to = cell_at((middles() - SIZE / 2) @ turn.T + SIZE / 2)  # Where each cell goes.
    sides = np.array([(WAYS == turn @ way).all(1).argmax() for way in WAYS])
    open, (cell, side) = np.empty_like(layout.open), np.divmod(layout.doors, 4)
    open[:, to[:, None], sides] = layout.open
    return Layout(open, 4 * to[cell] + sides[side], to[layout.buttons])


def test_what_the_models_are_shown_is_right_in_every_turn(play):
    """The frames are those of the turned mazes, and the actions lead from one to the next there."""
    data, rng = part(play, 400), torch.Generator().manual_seed(0)
    for number, turn in enumerate(TURNS):
        episode, frame = torch.randint(400, (30,), generator=rng), torch.randint(198, (30,), generator=rng)
        at, rows = (episode, frame, torch.full((30,), number)), np.arange(30)
        maze, scene = turned(maze_of(play, episode.numpy()), turn), data.scenes[episode, frame].numpy()
        here = data.where(*at).numpy().astype(float)
        expected = picture(here, maze, scene).transpose(0, 3, 1, 2)
        assert np.abs(255 * data.draw(*at).numpy() - expected).max() <= 1.01
        for action in data.moves(*at).numpy().astype(float).reshape(30, STRIDE, 2).swapaxes(0, 1):
            here = move(here, action, maze.scenes()[rows, scene], rows)
            scene = scene | maze.presses()[rows, cell_at(here)]
        np.testing.assert_allclose(here, data.where(episode, frame + STRIDE, at[2]).numpy(), atol=1e-4)


def test_the_rare_steps_are_those_where_a_button_is_pressed(play):
    """They are chosen by how much of the image changes, and nothing else."""
    data = part(play, 100)
    pressed = (data.scenes[:, 1:] != data.scenes[:, :-1]).sum().item()
    episode, frame = rare_steps(data, share=pressed / (100 * 200)).unbind(1)
    assert len(frame) == pressed > 10 and (data.scenes[episode, frame] != data.scenes[episode, frame + 1]).all()


def test_practice_shows_each_rare_step_in_every_turn_and_the_steps_around_it(play):
    data = part(play, 100)
    at, count = steps_to_practise(data, torch.Generator().manual_seed(0))
    episode, frame, _, lead = at
    pressed = data.scenes[episode, frame] != data.scenes[episode, frame + STRIDE]
    rare, presses = rare_steps(data).tolist(), (data.scenes[:, 1:] != data.scenes[:, :-1]).sum().item()
    assert len(frame) == count + len(rare) * STRIDE * 8 * 8
    each = product(rare, range(STRIDE), range(8), range(LEAD + 1))
    expected = [(e, min(max(f - back, 0), 200 - STRIDE), turn, steps) for (e, f), back, turn, steps in each]
    assert sorted(map(tuple, torch.stack(at)[:, :count].T.tolist())) == sorted(expected)
    assert pressed[:count].float().mean() >= presses / len(rare) > 0.5 and pressed[count:].float().mean() < 0.1
    assert frame.min() >= 0 and frame.max() <= 200 - STRIDE and lead.max() == LEAD


def test_the_model_imagines_its_way_to_a_rare_step(play):
    """This one counts the steps that it imagines, and adds up their actions."""

    class Counting:
        def encode(self, frames):
            return torch.zeros(len(frames), 5, 8, 8)

        def predict(self, states, actions):
            return states + torch.cat([torch.ones(len(states), 1), actions], 1)[:, :, None, None]

    data, lead = part(play, 4), torch.tensor([0, 1, 5, 7])
    episode, frame, turn = torch.arange(4), torch.tensor([50, 50, 50, 9]), torch.tensor([0, 3, 6, 1])
    states = led(Counting(), data, (episode, frame, turn), lead)[:, :, 0, 0]
    assert states[:, 0].tolist() == [0, 1, 5, 4]  # The last one has only 9 frames before it, so 4 steps of the model.
    for case, steps in enumerate((0, 1, 5, 4)):
        actions = data.actions[case, frame[case] - STRIDE * steps : frame[case]] @ data.turns[turn[case]].T
        torch.testing.assert_close(states[case, 1:], actions.unflatten(0, (-1, STRIDE)).sum(0).flatten())


def test_what_is_missed_around_the_largest_change_and_elsewhere():
    """Place (1, 1) changes by 10 and (6, 6) by 1. One prediction has the first change and not the second, and another
    has half of both."""
    before = torch.zeros(1, 4, 8, 8)
    after = before.clone()
    after[:, :, 1, 1], after[:, :, 6, 6] = 10, 1
    first = after.clone()
    first[:, :, 6, 6] = 0
    assert [x.item() for x in missed(first, before, after)] == [0, 1]
    assert [x.item() for x in missed(after / 2, before, after)] == [0.25, 0.25]


def test_a_new_model_says_that_nothing_changes_and_so_misses_all_of_the_change(play):
    world, data = Learner(Shape(8, 16, 16, across=8)), part(play, 40)
    images, *rest = data.windows(4, torch.Generator().manual_seed(0), LOOKS)
    states = world.encode(images.flatten(0, 1)).unflatten(0, images.shape[:2])
    assert losses(world, states, *rest)["missed"].item() == pytest.approx(1)


def test_a_larger_model_begins_with_all_that_the_one_before_has_learned(play):
    """And drawing the frames teaches its encoder."""
    start, data = Learner(SMALL), part(play, 40)
    world = grown(start, Shape(8, 16, 16, across=8), draws=True)
    for name, weights in start.state_dict().items():
        assert torch.equal(weights, world.state_dict()[name]), name
    images, *rest = data.windows(2, torch.Generator().manual_seed(0), LOOKS)
    states = world.encode(images.flatten(0, 1)).unflatten(0, images.shape[:2])
    losses(world, states, *rest, images)["drawn"].backward()
    assert world.encoder[0].weight.grad.abs().sum() > 0


def test_only_the_second_predictor_learns_and_it_learns(monkeypatch, play):
    """It can learn by heart which door opens in a single rare step. Here that is without ordinary windows and imagined
    steps, because this first model has learned nothing yet. All else in the model stays as it is."""
    monkeypatch.setattr(second, "losses", lambda *some: {"missed": torch.zeros(())})
    monkeypatch.setattr(second, "LEAD", 0)
    monkeypatch.setattr(second, "describe", lambda *some: "")
    monkeypatch.setattr(second, "foresight", lambda *some: (0, 0))
    torch.manual_seed(0)
    pressing = (play["scene"][:, 0] == 0) & (play["scene"][:, -1] > 0)
    first, data = Learner(SMALL), Frames({name: x[pressing][:5] for name, x in play.items()}, CPU)
    first.encoder[-1].weight.data *= 100  # So that its latent states change about as much as those of a trained one.
    world = grown(first, Shape(8, 16, 16, across=8), draws=False)
    at = rare_turned(data, rare_steps(data))
    before, after = (data.encoded(world, at[0], at[1] + ahead, at[2]) for ahead in (0, STRIDE))
    off = [missed(world.predict(before, data.moves(*at)), before, after)[1].item()]
    second.train_second(world, data, data, 150, 0, number=32, batch=1, rate=1e-2)
    off.append(missed(world.predict(before, data.moves(*at)), before, after)[1].item())
    assert off[0] == 1 and off[1] < 0.8
    for name, weights in first.state_dict().items():
        assert torch.equal(weights, world.state_dict()[name]), name


def test_a_model_learns_to_say_where_the_agent_is_in_what_it_imagines(play):
    """Only the two layers that say where the agent is change. Then they say of states that the model has imagined for
    a frame about what the old ones said of the frame itself, measured from the middle of the map."""
    torch.manual_seed(0)
    world, data = Learner(SMALL), part(play, 40)
    images, actions, _ = data.windows(100, torch.Generator().manual_seed(1), (0, 8))
    with torch.no_grad():
        here, there = world.encode(images.flatten(0, 1)).unflatten(0, (100, 2)).unbind(1)
        old = world.place(torch.cat([here, there]))
        for step in range(8):
            here = world.predict(here, actions[:, step])
    told = (old - old.mean(0) + SIZE)[100:]  # The middle of the map, in steps of the model, each half a cell long.
    before = {name: weights.clone() for name, weights in world.state_dict().items()}
    off = [(Learner(SMALL).place(here) - told).norm(dim=1).median().item()]
    keep_track(world, data, windows=100, steps=200)
    off.append((world.place(here) - told).norm(dim=1).median().item())
    assert off[1] < 0.5 * off[0]
    for name, weights in world.state_dict().items():
        assert name.startswith(("things.", "act.")) or torch.equal(weights, before[name]), name


class Shrunk:
    """Stands in for a model. Its latent states are the frames, shrunk to one pixel per cell: how much of it is the
    agent, its green and blue, and where in it the agent is. Its predictions are those of a function."""

    def __init__(self, predict=None):
        self.predict = predict

    def encode(self, frames):
        agent = (frames[:, :1] - frames[:, 1:].amax(1, keepdim=True) > 0.5).float()  # Yellow has too much green.
        across = (torch.arange(64) + 0.5) / 8
        x, y = across.expand(64, 64), across.flip(0)[:, None].expand(64, 64)
        return nn.functional.avg_pool2d(torch.cat([agent, frames[:, 1:], agent * x, agent * y], 1), 8)

    def place(self, states):
        """Where the agent is, as if it were measured from somewhere else, in steps of the model and from the top."""
        agent, x, y = states[:, [0, 3, 4]].sum((2, 3)).T
        return 2 * torch.stack([x, -y], 1) / agent[:, None] + 7


def test_the_compass_can_be_found_from_the_frames(play):
    compass = find_compass(Shrunk(), part(play, 40), number=1500)
    torch.testing.assert_close(compass, torch.tensor([[0.5, 0], [0, -0.5], [-3.5, 3.5]]), atol=0.12, rtol=0)


def test_doors_foreseen_and_false_alarms(play):
    data = part(play, 400)
    assert foresight(Shrunk(lambda states, actions: states), data) == (0, 0)  # Nothing ever changes.
    assert foresight(Shrunk(lambda states, actions: states + 1), data) == (0, 1)  # Everything does.


def test_the_command_trains_all_three_and_goes_on_where_it_stopped(monkeypatch, tmp_path, play):
    """In miniature. The search can load what it writes."""
    few = {name: x[:10] for name, x in play.items()}
    stand_ins = {
        "STEPS": dict.fromkeys(train.STEPS, 1),
        "Shape": partial(Shape, channels=8, encoder=16, predictor=16),
        "generate": lambda **some: {"arrays": few},
        "describe": lambda *some: "",
        "keep_track": partial(keep_track, windows=100, steps=1),
        "find_compass": partial(find_compass, number=100),
        "train": partial(train.train, batch=2),
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(train, name, stand_in)
    stand_ins = {
        "LEAD": 0,
        "describe": lambda *some: "",
        "foresight": lambda *some: (0, 0),
        "train_second": partial(second.train_second, number=16, batch=2),
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(second, name, stand_in)
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(tmp_path), "--device", "cpu"])
    train.main()
    worlds = {name: load(str(tmp_path / f"{name}.npz"), CPU)[0] for name in train.STEPS}
    assert [world.shape.across for world in worlds.values()] == [0, 0, 32]
    states = worlds["B"].encode(torch.rand(2, 3, 64, 64))
    assert states.shape == (2, 8, 8, 8)
    assert not torch.equal(worlds["B"].further(states, torch.ones(2, 4)), torch.zeros_like(states))
    written = {path.name: path.stat().st_mtime_ns for path in tmp_path.iterdir()}
    (tmp_path / "B.npz").unlink()
    train.main()  # Goes on from the finished training of B, which only has to be written again.
    again = {path.name: path.stat().st_mtime_ns for path in tmp_path.iterdir()}
    assert again.keys() == written.keys() and [x for x in written if again[x] != written[x]] == ["B.npz"]
