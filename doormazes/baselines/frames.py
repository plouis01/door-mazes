"""Frames on the GPU: as the grader draws them, but many times faster. The world models learn from them, and the
controls of the search see very many of them."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..maze import MOST, RADIUS, SIZE, Layout
from ..play import maze_of
from ..render import PIXELS, picture
from .copying import TURNS
from .world import STRIDE, World, in_parts


class Camera:
    """Draws frames like `render.picture`, to within 1 of 255 levels of brightness.

    Args:
        layout: M mazes.
        scene: (M,) the scene that each of them is in.
        device: Where to draw.
    """

    def __init__(self, layout: Layout, scene: np.ndarray, device: torch.device):
        parts = np.split(np.arange(len(scene)), np.arange(500, len(scene), 500))  # Which bounds the memory.
        away = np.full((len(scene), 2), -9.0)  # The agent is far outside.
        floor = np.concatenate([picture(away[some], layout[some], scene[some]) for some in parts])
        self.floor = torch.from_numpy(floor.transpose(0, 3, 1, 2)).contiguous().to(device)  # (M, 3, H, H)
        self.across = (torch.arange(SIZE * PIXELS, device=device) + 0.5) / PIXELS
        self.red = torch.tensor([255.0, 0, 0], device=device)[:, None, None]

    def __call__(self, maze: Tensor, positions: Tensor) -> Tensor:
        """(N,) which maze, (N, 2) where the agent is -> (N, 3, H, H) frames, from 0 to 1."""
        # The first row is the top of the maze, where y is largest.
        x, y = self.across - positions[:, :1], self.across.flip(0) - positions[:, 1:]
        away = (x[:, None].square() + y[:, :, None].square()).sqrt()
        agent = (0.5 - (away - RADIUS) * PIXELS).clamp(0, 1)[:, None]
        return (self.floor[maze] * (1 - agent) + self.red * agent).round() / 255


class Frames:
    """The play as a world model gets it: frames and the actions between them, in any of the 8 `TURNS`. The positions
    and the scenes serve to draw the frames. The models aren't told them.

    Args:
        arrays: The play, as `play.generate` makes it.
        device: Where to draw.
    """

    def __init__(self, arrays: dict, device: torch.device):
        self.device = device
        self.positions, self.actions = (arrays[name].to(device) for name in ("position", "action"))
        scenes, number = arrays["scene"].numpy().astype(int), 2**MOST
        shown, look = np.unique(np.arange(len(scenes))[:, None] * number + scenes, return_inverse=True)
        episode, scene = np.divmod(shown, number)  # Each maze in each of the scenes that its episode shows.
        self.scenes, self.look = (torch.tensor(x, device=device) for x in (scenes, look.reshape(scenes.shape)))
        self.camera = Camera(maze_of(arrays, episode), scene, device)
        self.turns = torch.tensor(TURNS, dtype=torch.float32, device=device)
        self.pixels = torch.tensor(np.stack([turned_pixels(turn) for turn in TURNS]), device=device)

    def where(self, episode: Tensor, frame: Tensor, turn: Tensor) -> Tensor:
        """(N,) each -> (N, 2) where the agent is in these frames."""
        middle = SIZE / 2
        return torch.einsum("nij,nj->ni", self.turns[turn], self.positions[episode, frame] - middle) + middle

    def draw(self, episode: Tensor, frame: Tensor, turn: Tensor) -> Tensor:
        """(N,) each -> (N, 3, H, H) frames. It draws them as they were recorded, and turns the images."""
        images = self.camera(self.look[episode, frame], self.positions[episode, frame])
        pixels = self.pixels[turn][:, None].expand(-1, 3, -1)
        return images.flatten(2).gather(2, pixels).view_as(images)

    def moves(self, episode: Tensor, frame: Tensor, turn: Tensor) -> Tensor:
        """(N,) each -> (N, 4) the two actions after these frames, as a step of the model takes them."""
        at = frame[:, None] + torch.arange(STRIDE, device=self.device)
        return torch.einsum("nij,ntj->nti", self.turns[turn], self.actions[episode[:, None], at]).flatten(1)

    @torch.no_grad()
    def encoded(self, world: World, episode: Tensor, frame: Tensor, turn: Tensor) -> Tensor:
        """(N,) each -> (N, C, 8, 8) the latent states of these frames."""
        return in_parts(lambda *at: world.encode(self.draw(*at)), episode, frame, turn)

    def windows(
        self, number: int, rng: torch.Generator, looks: tuple[int, ...], shown: int | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Windows from anywhere in the play, as long as the last of L `looks`: (N, L, 3, H, H) the frames after that
        many steps of the model, (N, K, 4) the two actions of each step, and (N, L, 2) the positions in the frames. With
        `shown`, only the first few of the L frames are drawn."""
        steps, (episodes, frames) = looks[-1], self.positions.shape[:2]
        most = episodes, frames - steps * STRIDE, len(TURNS)
        episode, first, turn = (torch.randint(n, (number,), generator=rng).to(self.device) for n in most)
        at = first[:, None] + torch.arange(steps * STRIDE, device=self.device)
        actions = torch.einsum("nij,ntj->nti", self.turns[turn], self.actions[episode[:, None], at])
        at = first[:, None] + STRIDE * torch.tensor(looks, device=self.device)  # (N, L)
        each = [episode[:, None].expand(at.shape), at, turn[:, None].expand(at.shape)]
        positions = self.where(*(x.flatten() for x in each)).unflatten(0, at.shape)
        images = self.draw(*(x[:, :shown].flatten() for x in each))
        return images.unflatten(0, (number, -1)), actions.reshape(number, steps, 2 * STRIDE), positions


def turned_pixels(turn: np.ndarray) -> np.ndarray:
    """(H * H,) which pixel of an image comes to each place once the maze is turned by one of `TURNS`."""
    size = SIZE * PIXELS
    row, column = np.divmod(np.arange(size**2), size)
    place = np.stack([column, size - 1 - row], -1) + 0.5 - size / 2  # As (x, y), from the middle.
    x, y = (place @ turn + size / 2 - 0.5).round().astype(int).T  # Turned back: the inverse of a turn is its transpose.
    return (size - 1 - y) * size + x
