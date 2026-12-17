"""The world models of the results and their search, as a policy for the grader."""

import hashlib
import os

import numpy as np
import pytest
import torch

from doormazes import grade
from doormazes.baselines import search
from doormazes.baselines.world import load

POLICY = "doormazes.baselines.search"
PARAMETERS = {"A": 253_692, "A-draws": 253_692, "B": 340_668}
# Of what the checkpoints hold: the models whose results the README shows.
DIGESTS = {"A": "b9482fcd90a5", "A-draws": "80aa018769d4", "B": "aea668b7dd03"}


def digest(path: str) -> str:
    """A sha256 prefix of what a checkpoint holds, whatever the zip file around it."""
    with np.load(path) as kept:
        parts = [name.encode() + kept[name].tobytes() for name in sorted(kept.files)]
    return hashlib.sha256(b"".join(parts)).hexdigest()[:12]


@pytest.mark.parametrize("name", PARAMETERS)
def test_the_weights_are_those_of_the_results(name):
    path = os.path.join(search.WEIGHTS, f"{name}.npz")
    assert digest(path) == DIGESTS[name]
    world, compass, enough = load(path, torch.device("cpu"))
    assert sum(x.numel() for x in world.parameters()) == PARAMETERS[name]
    assert compass.shape == (3, 2) and enough > 0
    assert bool(world.shape.across) == (name == "B"), "only B has a second predictor"


def test_the_search_plays_through_the_grader_without_peeking():
    r = grade.run(POLICY, levels=("none",), n=2, device="cpu", time_limit=1, policy_arg="B", seed=100, step_timeout=600)
    assert r["privileged"] == [] and r["stopped_early"] is None and r["nonfinite_actions"] == 0


def test_b_finds_its_way_through_mazes_without_doors():
    """On tasks that the policy was tuned on, never those of the dev and test sets."""
    r = grade.run(POLICY, levels=("none",), n=3, device="cpu", policy_arg="B", seed=100, step_timeout=600)
    assert r["levels"]["none"]["solved"] >= 2 / 3
