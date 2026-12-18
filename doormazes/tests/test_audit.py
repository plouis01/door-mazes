"""The adapter with which wmaudit audits the benchmark."""

import numpy as np
import pytest

wmaudit = pytest.importorskip("wmaudit")

from doormazes.audit import Doors  # noqa: E402
from doormazes.play import generate, maze_of  # noqa: E402
from doormazes.tasks import TOLERANCE, Tasks  # noqa: E402


def test_wmaudit_can_audit_it_and_finds_nothing_to_copy():
    result = wmaudit.audit(lambda seed: Doors("one", seed, tasks=2, episodes=10), [1001])
    assert result.solved.pop("best possible") == 2
    assert len(result.solved) == 6 and not any(result.solved.values())
    assert result.solved_at_start == result.recorded == result.recorded_moved == 0


def test_pieces_fit_where_they_were_recorded_but_hardly_anywhere_else():
    """They may cross a door only once it is open. Here, every episode of the play is a task in its own maze."""
    number = 60
    bench, arrays = Doors("two", 1001, tasks=number, episodes=number), generate(number)["arrays"]
    positions, scenes = arrays["position"].numpy().astype(float), arrays["scene"].numpy().astype(int)
    bench.tasks = Tasks(maze_of(arrays, np.arange(number)), positions[:, 0], positions[:, -1])
    fits, elsewhere = [], []
    for frame in range(0, 180, 20):
        bench.tasks.position, bench.tasks.scene = positions[:, frame], scenes[:, frame]
        for task in range(number):
            path = positions[task, frame : frame + 21]
            fits.append(bench.fits("position", task, path[None] / TOLERANCE)[0])
            moved = path[None] + np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])[:, None]
            elsewhere.append(bench.fits("position", task, moved / TOLERANCE).mean())
    assert np.mean(fits) == 1 and np.mean(elsewhere) < 0.5
