"""The world models of the results: an encoder that turns a frame into a map, and predictors that say how the next two
actions change it. In the style of PLDM (arXiv 2502.14819), which was made for mazes that a model has not seen.

A latent state is a map: 8 x 8 places with 32 numbers each, so that what the predictor learns about a wall in one place
holds in every other place. The first predictor looks at every place and its neighbours. B has a second one, which sums
up the whole map, for what the first can't see: that something happens in one place and changes another far away.

The models learned from the frames and actions of the play alone (see `train.py`). The weights here leave out two parts
of the models as they were trained: a probe, which learned to read the agent's true position for measurements, and the
head with which two of them learned to draw the frames. The search uses neither. The probe taught the rest nothing: its
gradients stopped at its input, and only counted when the gradients of all parts were clipped together.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SIZE = 8  # Places along each side of a map, one for each cell of the maze.
STRIDE = 2  # Steps of the world per step of the model.
MOST = 3.0  # The largest change that the second predictor can add to a number of a latent state.
PART = 1024  # Frames or latent states to work on at a time, which bounds the memory.


def in_parts(function, *inputs: Tensor) -> Tensor:
    """What a function makes of some inputs, a part of their rows at a time."""
    return torch.cat([function(*part) for part in zip(*(x.split(PART) for x in inputs))])


@dataclass(frozen=True)
class Shape:
    """How large a world model is."""

    channels: int = 32  # Numbers per place of the latent state.
    encoder: int = 64  # Width of the encoder.
    predictor: int = 128  # Width of the predictor...
    blocks: int = 2  # ... and how many blocks of two layers it has.
    across: int = 0  # If not 0, it has a second predictor, which sums up the whole map in this many numbers.


class Place(nn.Conv2d):
    """A convolution that looks at one place at a time."""

    def __init__(self, before: int, after: int):
        super().__init__(before, after, 1)

    def forward(self, x: Tensor) -> Tensor:
        """(N, C, H, W) -> (N, D, H, W)"""
        if x.shape[2:] != (1, 1):
            return super().forward(x)
        return F.linear(x.flatten(1), self.weight.flatten(1), self.bias)[:, :, None, None]


class Across(nn.Module):
    """The second predictor. It sums up what it finds in all places, and tells every place."""

    def __init__(self, channels: int, width: int, across: int):
        super().__init__()
        self.look = nn.Sequential(
            *(nn.Conv2d(channels + 2 * STRIDE, width, 3, 1, 1), nn.SiLU(), Place(width, width), nn.SiLU())
        )
        self.gather = Place(width, across)
        self.say = nn.Sequential(Place(width + across, width), nn.SiLU(), Place(width, channels))

    def forward(self, states: Tensor) -> Tensor:
        """(N, C + 4, 8, 8) latent states and the next two actions -> (N, C, 8, 8) what else they change. No change is
        larger than `MOST`."""
        x = self.look(states)
        told = SIZE * self.gather(x).mean((2, 3), keepdim=True)
        return MOST * torch.tanh(self.say(torch.cat([x, told.expand(-1, -1, *x.shape[2:])], 1)) / MOST)


class Where(nn.Module):
    """Says where some things are in a latent state: which place each is at, and where within it."""

    def __init__(self, channels: int, things: int = 1, width: int = 64):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, width, 1), nn.SiLU(), nn.Conv2d(width, 3 * things, 1))
        rows, columns = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
        self.register_buffer("middles", torch.stack([columns, SIZE - 1 - rows]).float() + 0.5)  # (2, 8, 8) as (x, y)

    def forward(self, states: Tensor) -> Tensor:
        """(N, C, 8, 8) -> (N, K, 2) positions in places, or (N, 2) of one thing."""
        score, offset = self.layers(states).unflatten(1, (-1, 3)).split([1, 2], 2)
        share = score.flatten(2).softmax(2).view_as(score)
        return (share * (self.middles + offset)).sum((3, 4)).squeeze(1)


class World(nn.Module):
    """The encoder, the predictor, and the head that says where the agent is, in a frame of reference that the model
    made up to explain the actions."""

    def __init__(self, shape: Shape):
        super().__init__()
        self.shape, (c, e, p) = shape, (shape.channels, shape.encoder, shape.predictor)
        self.encoder = nn.Sequential(
            *(nn.Conv2d(3, e // 2, 4, 2, 1), nn.SiLU(), nn.Conv2d(e // 2, e, 4, 2, 1), nn.SiLU()),
            *(nn.Conv2d(e, e, 4, 2, 1), nn.SiLU(), nn.Conv2d(e, e, 3, 1, 1), nn.SiLU(), nn.Conv2d(e, c, 1)),
        )
        self.look = nn.Conv2d(c + 2 * STRIDE, p, 3, 1, 1)
        self.think = nn.ModuleList(
            nn.Sequential(nn.SiLU(), Place(p, p), nn.SiLU(), Place(p, p)) for _ in range(shape.blocks)
        )
        self.change = nn.Sequential(nn.SiLU(), Place(p, c))
        self.things, self.act = Where(c, 4), nn.Linear(8, 2, bias=False)
        if shape.across:
            self.second = Across(c, p, shape.across)

    def encode(self, frames: Tensor) -> Tensor:
        """(N, 3, 64, 64) frames, from 0 to 1 -> (N, C, 8, 8) latent states."""
        return self.encoder(2 * frames - 1)

    def predict(self, states: Tensor, actions: Tensor) -> Tensor:
        """(N, C, 8, 8) latent states, (N, 4) the next two actions -> (N, C, 8, 8) the latent states after them."""
        x = self.look(self.given(states, actions))
        for block in self.think:
            x = x + block(x)
        after = states + self.change(x)
        return after + self.further(states, actions) if self.shape.across else after

    def given(self, states: Tensor, actions: Tensor) -> Tensor:
        """(N, C, 8, 8) latent states, (N, 4) the next two actions -> (N, C + 4, 8, 8) both, the actions everywhere."""
        return torch.cat([states, actions[:, :, None, None].expand(-1, -1, *states.shape[2:])], 1)

    def further(self, states: Tensor, actions: Tensor) -> Tensor:
        """The same inputs -> (N, C, 8, 8) the part of the change that the second predictor adds."""
        return self.second(self.given(states, actions))

    def place(self, states: Tensor) -> Tensor:
        """(N, C, 8, 8) latent states -> (N, 2) where the agent is: 1 is how far an action of 1 goes along an axis in a
        step of the model."""
        return self.act(self.things(states).flatten(1))


def load(path: str, device: torch.device) -> tuple[World, Tensor, float]:
    """A world model, and what its search needs besides: its compass, (3, 2), which turns its places into cells of the
    map, and how much a place has to change for the search to notice. Both were found from the play, see `search.py`.

    A checkpoint is a plain .npz file: the shape as JSON, every tensor of the model as `weights.NAME`, the compass, and
    the threshold."""
    with np.load(path) as kept:
        shape, compass, enough = json.loads(str(kept["shape"])), kept["compass"], float(kept["enough"])
        weights = {k.removeprefix("weights."): kept[k] for k in kept.files if k.startswith("weights.")}
    world = World(Shape(**shape)).to(device)
    world.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return world.eval(), torch.from_numpy(compass).to(device), enough


def save(path: str, world: World, compass: Tensor, enough: float, **about: str) -> None:
    """Write a checkpoint that `load` reads. `about` says what the model is, in words."""
    weights = {f"weights.{k}": v.detach().cpu().numpy() for k, v in world.state_dict().items()}
    texts = {k: np.array(v) for k, v in about.items()}
    shape = np.array(json.dumps(asdict(world.shape)))
    np.savez_compressed(path, shape=shape, compass=compass.cpu().numpy(), enough=np.array(enough), **weights, **texts)
