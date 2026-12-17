"""Play data: an agent wanders through mazes with doors and buttons at random. No goals, no demos of reaching anything.

Each action is uniform in [-1, 1]^2 and held for 1 to HOLD steps. The play takes place in MAZES mazes, none of which
holds a task, with the same number of episodes in each (episode e is in maze e % MAZES). Every episode has two doors and
their buttons in new places, drawn as for the tasks: a door in a random opening, its button in a random cell at least 3
cells away. The agent starts in a random place. In about one episode in five it walks into a button by chance, which
is about one step in a thousand.

One data set of 2,000 episodes x 200 steps (400k steps). The first 500 episodes are the 100k-step size, and still cover
all 40 mazes.

States and actions only (about 7 MB); render any frame with the grader's own renderer (see `frames`).

    python -m doormazes.play --out play.pt       # under a second on a CPU
    arrays = torch.load("play.pt")["arrays"]
    images = frames(arrays, 0)                               # uint8 [201, 64, 64, 3], the first episode
"""

from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import torch

from .maze import CLEAR, MOST, SIZE, Layout, cell_at, corners, draw_doors, draw_mazes, move

SIZES = {"100k": 500, "400k": 2000}
MAZES = 40
LENGTH = 200  # Steps per episode, so 201 frames.
HOLD = 8
SEED = 0
# digest() of the default data set, which a Mac, Linux and Windows make bit for bit. numpy's `uniform(lo, hi)` rounds
# once on a Mac (a fused multiply-add) and can round twice on x86, so the episodes' starts can differ in their last
# bits. The positions are stored in float32, which has rounded that away: the digest matched on Linux and Windows.
REFERENCE_DIGEST = "e8a9b761eee2"


def layouts(episodes: int = SIZES["400k"], seed: int = SEED) -> Layout:
    """The maze of each episode. There are only MAZES different ones, but the doors and buttons move every episode."""
    rng = np.random.default_rng([seed, 7])
    return draw_doors(rng, draw_mazes(rng, MAZES, SIZE)[np.arange(episodes) % MAZES], MOST)


def generate(episodes: int = SIZES["400k"], seed: int = SEED, length: int = LENGTH) -> dict:
    """Play in the mazes of `layouts`. Returns {"arrays": {...}, "meta": {...}} with CPU tensors:
    position float32 [E, L+1, 2] (in cells), action float32 [E, L, 2] (action t leads from frame t to t + 1),
    scene uint8 [E, L+1] (which doors are open, as bits), and the mazes: open bool [E, 64, 4] (the open sides of each
    cell once all doors are open, in the order right, up, left, down), door int16 [E, 2] (4 * cell + side) and
    button int16 [E, 2] (the cell of each door's button).

    A smaller set is the first episodes of the full one: the random draws depend on how many episodes there are, so
    the full set is made and cut."""
    wanted, episodes = episodes, max(episodes, SIZES["400k"])
    layout = layouts(episodes, seed)
    rng, rows = np.random.default_rng([seed, 8]), np.arange(episodes)
    sides, press = layout.scenes(), layout.presses()
    number, sides = sides.shape[1], sides.reshape(-1, *sides.shape[2:])
    positions, actions = np.empty((2, episodes, length + 1, 2), np.float32)
    scenes = np.empty((episodes, length + 1), int)
    here = corners(rng.integers(SIZE**2, size=episodes)) + rng.uniform(CLEAR, 1 - CLEAR, (episodes, 2))
    scene, action, left = press[rows, cell_at(here)], np.empty_like(here), np.zeros(episodes, int)
    for t in range(length + 1):
        new = left == 0
        action[new], left[new] = rng.uniform(-1, 1, (new.sum(), 2)), rng.integers(1, HOLD + 1, new.sum())
        positions[:, t], actions[:, t], scenes[:, t] = here, action, scene
        here, left = move(here, action, sides, rows * number + scene), left - 1
        scene = scene | press[rows, cell_at(here)]
    arrays = {
        "position": positions,
        "action": actions[:, :-1],  # The last one was drawn, but never played.
        "scene": scenes.astype(np.uint8),
        "open": layout.open,
        "door": layout.doors.astype(np.int16),
        "button": layout.buttons.astype(np.int16),
    }
    arrays = {name: torch.from_numpy(np.ascontiguousarray(x[:wanted])) for name, x in arrays.items()}
    meta = {"seed": seed, "episodes": wanted, "length": length, "sizes": SIZES, "mazes": MAZES, "hold": HOLD}
    return {"arrays": arrays, "meta": meta}


def maze_of(arrays: dict, episodes: np.ndarray) -> Layout:
    """The mazes of some episodes, as a `Layout`."""
    return Layout(*(arrays[k][episodes].numpy().astype(t) for k, t in (("open", bool), ("door", int), ("button", int))))


def frames(arrays: dict, episode: int) -> np.ndarray:
    """uint8 (L+1, 64, 64, 3) the images of one episode, as the grader draws them."""
    from .render import picture  # Fine for training; keep it out of the graded policy.

    steps = arrays["position"].shape[1]
    layout = maze_of(arrays, np.full(steps, episode))
    return picture(
        arrays["position"][episode].numpy().astype(float), layout, arrays["scene"][episode].numpy().astype(int)
    )


def digest(arrays: dict) -> str:
    return hashlib.sha256(b"".join(arrays[k].contiguous().numpy().tobytes() for k in sorted(arrays))).hexdigest()[:12]


def stats(arrays: dict) -> dict:
    """How often buttons are pressed, and how much of the mazes the agent sees."""
    scene, position = arrays["scene"].numpy(), arrays["position"].numpy()
    pressed = np.diff(scene.astype(int), axis=1) != 0
    cells = cell_at(position.astype(float))
    seen = np.mean([len(np.unique(row)) for row in cells]) / SIZE**2
    return {
        "episodes_with_a_press": int(pressed.any(1).sum()),
        "steps_with_a_press": round(float(pressed.mean()), 4),
        "cells_seen_per_episode": round(float(seen), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=SIZES["400k"])
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    t0 = time.perf_counter()
    data = generate(a.episodes, a.seed)
    data["meta"]["stats"] = stats(data["arrays"])
    data["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
    data["meta"]["digest"] = digest(data["arrays"])
    torch.save(data, a.out)
    print(data["meta"])
    if a.episodes == SIZES["400k"] and a.seed == SEED:
        same = data["meta"]["digest"] == REFERENCE_DIGEST
        print(
            "matches the reference play data" if same else f"differs from the reference play data ({REFERENCE_DIGEST})"
        )


if __name__ == "__main__":
    main()
