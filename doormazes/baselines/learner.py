"""A world model while it learns: what it needs only then, the terms of its loss, and how it is measured on the way."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..render import PIXELS
from .frames import Frames
from .world import STRIDE, Across, Shape, Where, World

LOOKS = (0, 1, 2, 3, 4, 6, 8, 12, 16)  # The steps of the model after which training compares it with a frame.


class Learner(World):
    """A world model with what it needs only to learn: the probe, and with `draws` a head that draws the frames. At
    first it predicts that nothing changes."""

    def __init__(self, shape: Shape, draws: bool = False):
        super().__init__(replace(shape, across=0))
        self.shape, self.draws = shape, draws
        # In this order, because it decides which random numbers each layer gets.
        self.probe = Where(shape.channels)
        if draws:
            self.paint = nn.Sequential(nn.Conv2d(shape.channels, 3 * PIXELS**2, 1), nn.PixelShuffle(PIXELS))
        if shape.across:
            self.second = Across(shape.channels, shape.predictor, shape.across)
        for layer in [self.change[1], *([self.second.say[2]] if shape.across else [])]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def inverse(self, before: Tensor, after: Tensor) -> Tensor:
        """Two latent states -> (N, 2) the mean of the two actions between them."""
        return self.place(after) - self.place(before)


def grown(start: Learner, shape: Shape, draws: bool) -> Learner:
    """A larger model, which begins with all that another one has learned."""
    world = Learner(shape, draws)
    world.load_state_dict({**world.state_dict(), **start.state_dict()})
    return world


def losses(
    world: Learner, states: Tensor, actions: Tensor, positions: Tensor, frames: Tensor | None = None
) -> dict[str, Tensor]:
    """The terms of the loss on some windows, each before it is weighted.

    Args:
        world: The model.
        states: (B, L, C, 8, 8) the latent states of the frames after each of `LOOKS` steps of the model.
        actions: (B, K, 4) the two actions of each step.
        positions: (B, L, 2) for the probe.
        frames: (B, L, 3, H, H) the frames, if the model draws them.
    """
    here, missed = states[:, 0], []
    read = [(world.probe(here.detach()) - positions[:, 0]).square().sum(1).mean()]
    for step in range(1, LOOKS[-1] + 1):
        here = world.predict(here, actions[:, step - 1])
        if step in LOOKS:
            look = LOOKS.index(step)
            changed = (states[:, look] - states[:, 0]).square().mean()
            missed.append((here - states[:, look]).square().mean() / changed)
            read.append((world.probe(here.detach()) - positions[:, look]).square().sum(1).mean())
    pairs = [look for look in range(1, len(LOOKS)) if LOOKS[look] == LOOKS[look - 1] + 1]  # Frames one step apart.
    guess = world.inverse(*(states[:, [look - back for look in pairs]].flatten(0, 1) for back in (1, 0)))
    action = actions.unflatten(-1, (STRIDE, 2)).mean(-2)[:, [LOOKS[look] - 1 for look in pairs]].flatten(0, 1)
    numbers = states.movedim(2, -1).flatten(0, -2)  # (B * L * 64, C)
    numbers = numbers - numbers.mean(0)
    # In parts, because PyTorch 2.9.1 sometimes gets this product wrong on a Mac's GPU from 65,537 rows on.
    covariance = sum(part.T @ part for part in numbers.split(2**14)) / (len(numbers) - 1)
    spread = covariance.diagonal().clamp(min=1e-6).sqrt()
    return {
        # The share of the change in the latent states that the predictions miss, averaged over the steps ahead. Without
        # dividing by the change, the encoder leaves the agent out: the walls never change, so they are easy to predict.
        "missed": torch.stack(missed).mean(),
        "action": F.mse_loss(guess, action),
        "variance": F.relu(1 - spread).mean(),  # Every number has to vary...
        "covariance": (covariance - covariance.diag().diag()).square().sum() / len(covariance),  # ... on its own.
        "probe": torch.stack(read).mean(),
        **({} if frames is None else {"drawn": F.mse_loss(world.paint(states.flatten(0, 1)), frames.flatten(0, 1))}),
    }


@torch.no_grad()
def errors(world: Learner, play: Frames, ahead: int = 48, number: int = 400, seed: int = 5) -> dict[int, np.ndarray]:
    """How far off the model is after some steps of the world, in cells: {steps: (N,) distances}, read by the probe.
    After 0 steps, that is how well the probe reads an encoded frame."""
    looks = tuple(range(ahead // STRIDE + 1))
    images, actions, positions = play.windows(number, torch.Generator().manual_seed(seed), looks, shown=1)
    here, result = world.encode(images[:, 0]), {}
    for step in looks:
        result[step * STRIDE] = (world.probe(here) - positions[:, step]).norm(dim=1).cpu().numpy()
        if step < looks[-1]:
            here = world.predict(here, actions[:, step])
    return result


def describe(world: Learner, play: Frames, steps: tuple[int, ...] = (0, 2, 6, 12, 24, 48)) -> str:
    off = errors(world, play)
    middle = ", ".join(f"{np.median(off[k]):.2f}" for k in steps)
    far = ", ".join(f"{(off[k] > 0.5).mean():.0%}" for k in steps)
    return f"after {', '.join(map(str, steps))} steps off by {middle} cells, by more than half a cell in {far}"
