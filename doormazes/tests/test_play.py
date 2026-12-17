"""Checks for the play data. Run: python -m pytest doormazes/tests -q"""

import numpy as np
import torch

from doormazes import play
from doormazes.maze import SIZE, cell_at, neighbours


def test_play_is_repeatable_and_valid():
    a, b = play.generate(32, length=60), play.generate(32, length=60)
    assert all(torch.equal(a["arrays"][k], b["arrays"][k]) for k in a["arrays"])
    arrays = a["arrays"]
    assert arrays["position"].shape == (32, 61, 2) and arrays["action"].shape == (32, 60, 2)
    assert arrays["action"].abs().max() <= 1 and arrays["open"].shape == (32, SIZE**2, 4)
    full = play.generate(length=60)["arrays"]
    assert all(torch.equal(full[k][:32], arrays[k]) for k in arrays), (
        "a smaller set is the first episodes of the full one"
    )


def test_the_agent_presses_buttons_now_and_then_and_never_goes_through_a_closed_door():
    arrays = play.generate()["arrays"]
    assert play.digest(arrays) == play.REFERENCE_DIGEST
    stats = play.stats(arrays)
    assert 300 < stats["episodes_with_a_press"] < 500, stats  # About one episode in five.
    episodes = np.arange(len(arrays["scene"]))
    layout, scene = play.maze_of(arrays, episodes), arrays["scene"].numpy().astype(int)
    sides, cells = layout.scenes(), cell_at(arrays["position"].numpy().astype(float))
    for t in range(cells.shape[1] - 1):
        moved = np.flatnonzero(cells[:, t + 1] != cells[:, t])
        here, there = cells[moved, t], cells[moved, t + 1]
        open = sides[moved, scene[moved, t], here]
        assert ((neighbours(SIZE)[here] == there[:, None]) & open).any(1).all()


def test_frames_show_the_episode():
    arrays = play.generate(4, length=10)["arrays"]
    images = play.frames(arrays, 1)
    assert images.shape == (11, 64, 64, 3) and images.dtype == np.uint8
    red = (images[..., 0] > 200) & (images[..., 1] < 50)
    assert red.any((1, 2)).all(), "the agent shows in every frame"
