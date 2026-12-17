"""The physics and the images: walls and closed doors stop the agent, a button opens its door for good, and the frames
show what the agent has to know. Run: python -m pytest doormazes/tests -q"""

import numpy as np

from doormazes.maze import CLEAR, SIZE, Layout, cell_at, draw_doors, draw_mazes, neighbours
from doormazes.render import Camera, picture
from doormazes.tasks import Tasks

DOOR_CELL, BUTTON_CELL = 2 * SIZE, 6 * SIZE + 5  # Cells (2, 0) and (6, 5).


def comb() -> Layout:
    """A maze drawn by hand: every row is a corridor from left to right, and the left column joins the rows. A door
    closes the way from cell (2, 0) to (3, 0). Its button is in cell (6, 5), which the agent can reach without it."""
    open = np.zeros((1, SIZE**2, 4), bool)
    for x in range(SIZE):
        for y in range(SIZE):
            cell = x * SIZE + y
            open[0, cell, 0] = x < SIZE - 1  # Right.
            open[0, cell, 2] = x > 0  # Left.
            open[0, cell, 1] = x == 0 and y < SIZE - 1  # Up, in the left column only.
            open[0, cell, 3] = x == 0 and y > 0  # Down.
    return Layout(open, np.array([[4 * DOOR_CELL + 0]]), np.array([[BUTTON_CELL]]))


def at(layout: Layout, start: tuple[float, float]) -> Tasks:
    tasks = Tasks(layout, np.array([start], float), np.array([[7.5, 0.5]]))
    tasks.reset()
    return tasks


def push(tasks: Tasks, action: tuple[float, float], steps: int) -> None:
    for _ in range(steps):
        tasks.step(np.array([action], float), np.array([True]))


def test_a_closed_door_stops_the_agent_like_a_wall():
    tasks = at(comb(), (2.5, 0.5))
    push(tasks, (1, 0), 10)
    assert tasks.position[0, 0] <= 3 - CLEAR + 1e-12 and tasks.scene[0] == 0


def test_the_button_opens_the_door_for_good():
    tasks = at(comb(), (0.5, 0.5))
    push(tasks, (1, 0), 40)  # Along the bottom row, to the closed door.
    assert cell_at(tasks.position)[0] == DOOR_CELL and tasks.scene[0] == 0
    push(tasks, (-1, 0), 40)
    push(tasks, (0, 1), 20)  # Up the left column to row 5 ...
    push(tasks, (1, 0), 30)  # ... and right along it, through the button's cell (6, 5).
    assert tasks.position[0, 0] > 7 and tasks.position[0, 1] == 5.5 and tasks.scene[0] == 1
    push(tasks, (-1, 0), 40)  # Back to the left column,
    push(tasks, (0, -1), 30)  # down to row 0,
    push(tasks, (1, 0), 40)  # and through the open door to the end of the row.
    assert tasks.position[0, 0] > 7 and tasks.scene[0] == 1


def test_the_agent_only_ever_crosses_open_sides():
    """Random play in random mazes with random doors: every change of cell goes through a side that is open then."""
    rng = np.random.default_rng(0)
    layout = draw_doors(rng, draw_mazes(rng, 64), 2)
    start = np.stack(np.divmod(rng.integers(SIZE**2, size=64), SIZE), -1) + rng.uniform(CLEAR, 1 - CLEAR, (64, 2))
    tasks = Tasks(layout, start, start)
    tasks.reset()
    for _ in range(300):
        before, open = tasks.cell, tasks.open
        tasks.step(rng.uniform(-1, 1, (64, 2)), np.ones(64, bool))
        moved = np.flatnonzero(tasks.cell != before)
        through = (neighbours(SIZE)[before[moved]] == tasks.cell[moved, None]) & open[moved, before[moved]]
        assert through.any(1).all()
        inside = tasks.position - np.floor(tasks.position)
        assert (np.linalg.norm(inside - np.round(inside), axis=1) >= CLEAR - 1e-9).all()  # Clear of every post.


def test_a_closed_door_and_its_button_show_in_their_colour_until_pressed():
    layout = comb()
    closed, opened = (picture(np.array([[0.5, 7.5]]), layout, np.array([scene]))[0] for scene in (0, 1))
    # The door is a bar across the line x = 3 in the bottom row, the button a square in the middle of cell (6, 5).
    for image, door, button in ((closed, (51, 51, 255), (0, 0, 255)), (opened, (255, 255, 255), (255, 255, 255))):
        assert tuple(image[60, 23]) == door and tuple(image[60, 24]) == door
        assert tuple(image[19, 51]) == button
    assert tuple(closed[3, 3]) == (255, 0, 0)  # The agent, top left.


def test_the_camera_draws_like_picture_bit_for_bit():
    rng = np.random.default_rng(1)
    layout = draw_doors(rng, draw_mazes(rng, 32), 2)
    start = np.stack(np.divmod(rng.integers(SIZE**2, size=32), SIZE), -1) + rng.uniform(CLEAR, 1 - CLEAR, (32, 2))
    tasks, camera = Tasks(layout, start, start), Camera(layout)
    tasks.reset()
    for _ in range(100):
        assert np.array_equal(camera(tasks.position, tasks.scene), picture(tasks.position, layout, tasks.scene))
        tasks.step(rng.uniform(-1, 1, (32, 2)), np.ones(32, bool))
