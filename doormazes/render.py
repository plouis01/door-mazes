"""The images that a policy gets: 64 x 64 RGB, 8 pixels per cell.

White floor, black walls, a red agent. A closed door is a bar in its colour where a wall would be, and its button a
square in the middle of a cell, in the same colour: the first door blue, the second yellow. Once the button is
pressed, both are gone. The first row of an image is the top of the maze, where y is largest, and the edge of the image
runs along the middle of the border. The goal image shows the maze with the agent at the goal and no doors left.

    images = picture(positions, layout, scene)           # uint8 (B, 64, 64, 3)
    camera = Camera(layout); images = camera(positions, scene)   # the same, faster when called again and again
"""

from __future__ import annotations

import numpy as np

from .maze import RADIUS, WALL, WAYS, Layout, neighbours

PIXELS = 8  # Per cell.
PLATE = 0.4  # Half the width of a button.
COLOURS = np.array([(0, 0, 255), (255, 210, 0)]) / 255  # Of each door and its button: blue and yellow.


def picture(positions: np.ndarray, layout: Layout, scene: np.ndarray, pixels: int = PIXELS) -> np.ndarray:
    """(M, 2) positions in M mazes, and the (M,) scenes -> (M, H, H, 3) uint8 images."""
    walls = draw_walls(layout.open, pixels)[..., None]
    agent = draw_agent(positions, layout.size, pixels)[..., None]
    return np.round(255 * (draw_floor(layout, scene, pixels) * (1 - walls) * (1 - agent) + agent * (1, 0, 0))).astype(
        np.uint8
    )


class Camera:
    """Draws the frames of M mazes like `picture`, bit for bit, but draws a maze again only when one of its doors opens.

    Args:
        layout: The M mazes.
        pixels: Per cell.
    """

    def __init__(self, layout: Layout, pixels: int = PIXELS):
        self.layout, self.pixels, self.scene = layout, pixels, np.full(len(layout), -1)
        self.ground = np.empty((len(layout), layout.size * pixels, layout.size * pixels, 3))

    def __call__(self, positions: np.ndarray, scene: np.ndarray) -> np.ndarray:
        """(M, 2) positions, (M,) scenes -> (M, H, H, 3) uint8 images."""
        new = np.flatnonzero(scene != self.scene)
        if len(new):
            # floor * (1 - walls) * (1 - agent) is (floor * (1 - walls)) * (1 - agent), so this changes no bit.
            walls = draw_walls(self.layout.open[new], self.pixels)[..., None]
            self.ground[new] = draw_floor(self.layout[new], scene[new], self.pixels) * (1 - walls)
            self.scene = np.array(scene)
        agent = draw_agent(positions, self.layout.size, self.pixels)[..., None]
        return np.round(255 * (self.ground * (1 - agent) + agent * (1, 0, 0))).astype(np.uint8)


def draw_floor(layout: Layout, scene: np.ndarray, pixels: int) -> np.ndarray:
    """(M, H, H, 3) the floor of M mazes in (M,) scenes, from 0 to 1: white, with the doors and buttons left."""
    _, inside, cell = raster(layout.size, pixels)
    floor = np.ones((len(scene), *cell.shape, 3))
    for door, colour in enumerate(COLOURS[: layout.doors.shape[1]]):
        at, side = np.divmod(layout.doors[:, door], 4)
        left = (scene >> door & 1 == 0)[:, None, None]
        bar = np.zeros((len(scene), *cell.shape))
        for here, way in (at, side), (neighbours(layout.size)[at, side], (side + 2) % 4):
            near = cover(0.5 - np.einsum("hwk,mk->mhw", inside, WAYS[way]) - WALL, pixels)
            bar = np.maximum(bar, (cell == here[:, None, None]) * near)
        plate = cover(np.abs(inside).max(-1) - PLATE, pixels) * (cell == layout.buttons[:, door, None, None])
        for shape in bar, plate:
            floor += (left * shape)[..., None] * (colour - floor)
    return floor


def draw_walls(open: np.ndarray, pixels: int) -> np.ndarray:
    """(N, C, 4) mazes -> (N, H, H) how much of each pixel the walls cover. Doors are not walls here."""
    _, inside, cell = raster(round(open.shape[1] ** 0.5), pixels)
    post = np.linalg.norm(0.5 - np.abs(inside), axis=-1)  # From the nearest corner of the cell.
    walls = cover(post - WALL, pixels) * np.ones((len(open), 1, 1))
    for side, way in enumerate(WAYS):
        walls = np.maximum(walls, ~open[:, cell, side] * cover(0.5 - inside @ way - WALL, pixels))
    return walls


def draw_agent(positions: np.ndarray, size: int, pixels: int) -> np.ndarray:
    """(N, 2) positions -> (N, H, H) how much of each pixel the agent covers."""
    spots, _, _ = raster(size, pixels)
    return cover(np.linalg.norm(spots - positions[:, None, None], axis=-1) - RADIUS, pixels)


def raster(size: int, pixels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each pixel of an image: (H, H, 2) the coordinates of its middle, in cells, (H, H, 2) where that is seen from
    the middle of its cell, and (H, H) the number of this cell."""
    across = (np.arange(size * pixels) + 0.5) / pixels
    spots = np.stack(np.meshgrid(across, across[::-1]), -1)
    return spots, spots - np.floor(spots) - 0.5, (np.floor(spots) @ [size, 1]).astype(int)


def cover(outside: np.ndarray, pixels: int) -> np.ndarray:
    """How much of a pixel a shape covers whose edge is `outside` cells away from the pixel's middle."""
    return np.clip(0.5 - outside * pixels, 0, 1)
