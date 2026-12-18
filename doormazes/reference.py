"""The references with the true state, on the grader's own task sets: the solver, hand-written rules, and baselines.

They read the agent's position and the walls directly, so they are not methods. The solver knows the maze and its
doors and is the ceiling: it solves every task in exactly 60 steps. The rules know only the walls of the cells that
they have come across, and show what a task takes: none of them gets far, even when told which button comes next.
They run in the grader's process, with the grader's tasks, physics and success rule, in a few seconds on a CPU.

The baselines take longer. Each kind is explained in its module:

- `copying` plays recorded pieces, moved, turned and mirrored to where they fit (`baselines/copying.py`).
- `shooting` plans like LeWM and PLDM, with the true physics as its model (`baselines/shooting.py`).
- `perfect`, `told` and `seen` are the search of the world models with part of the job done for the model
  (`baselines/controls.py`).

    python -m doormazes.reference --split dev --out results.jsonl                  # the solver
    python -m doormazes.reference --split dev --rule all --out results.jsonl       # and every rule
    python -m doormazes.reference --split dev --baseline copying --out results.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable

import numpy as np

from . import grade as G
from . import tasks as T
from .rules import Solver, rules

# What the baselines of each kind have learned from, and how they choose actions.
BASELINES = {
    "copying": ("nothing (copies the play 400k)", "recorded pieces, moved, turned and mirrored"),
    "shooting": ("nothing", "cross-entropy method with the true physics, straight-line distance"),
    "perfect": ("nothing", "breadth-first search with the true physics"),
    "told": ("play 400k", "breadth-first search over imagined cells, told which button comes next"),
    "seen": ("play 400k", "breadth-first search with the true physics, seen through the model"),
}


def baselines(kind: str, seed: int, model: str = "B", device: str = "cpu") -> dict[str, Callable[[], object]]:
    """The baselines of a kind by the name used in reports. `seed` is for shooting, `model` and `device` for the
    controls of a world model."""
    if kind == "copying":
        from .baselines.copying import copiers
        from .play import generate

        return copiers(generate()["arrays"])
    if kind == "shooting":
        from .baselines.shooting import shooters

        return shooters(seed)
    from .baselines.controls import controls

    return controls(kind, model, device)


def score(make, split: str = "dev", levels: tuple[str, ...] = tuple(T.LEVELS), n: int = G.N_TASKS, seed=None) -> dict:
    """Run a policy with the true state, made fresh for every level by `make()`, and summarize it like the grader."""
    judges, sets, t0 = {}, [], time.perf_counter()
    for level in levels:
        tasks = G.task_set(split, level, n, seed)
        arrived = T.arrival(tasks, make(), T.TIME_LIMIT)
        judge = T.Judge(tasks.target)
        judge.solved, judge.solved_at = np.isfinite(arrived), np.where(np.isfinite(arrived), arrived, -1).astype(int)
        judges[level] = judge
        sets.append(tasks)
    r = G.summarize(judges, split if seed is None else f"seed {seed}", G.digest(sets), T.TIME_LIMIT, None)
    return {**r, "elapsed_s": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev", choices=sorted(G.SEEDS))
    ap.add_argument("--level", default="all", choices=["all", *T.LEVELS], help="doors per maze (default: all levels)")
    ap.add_argument("--seed", type=int, default=None, help="score another task seed instead of a split")
    ap.add_argument("--tasks", type=int, default=G.N_TASKS)
    ap.add_argument("--rule", default="", help='a rule by its name in rules.rules(), or "all"; by default the solver')
    ap.add_argument("--baseline", default="", choices=list(BASELINES), help="the baselines of a kind, see above")
    ap.add_argument("--model", default="B", help="for told and seen: A, A-draws, B, or the path of a checkpoint")
    ap.add_argument("--device", default="cpu", help="for told and seen: where the model runs")
    ap.add_argument("--out", default="", help="append the results as JSON lines to this file")
    a = ap.parse_args()
    known = rules()
    chosen = {"Solver": Solver} if not a.rule else known if a.rule == "all" else {a.rule: known[a.rule]}
    trained_on, planner = "nothing", "a hand-written rule" if a.rule else "the solver's shortest way"
    if a.baseline:
        chosen = baselines(a.baseline, G.SEEDS[a.split] if a.seed is None else a.seed, a.model, a.device)
        trained_on, planner = BASELINES[a.baseline]
    for name, make in chosen.items():
        r = score(make, a.split, tuple(T.LEVELS) if a.level == "all" else (a.level,), a.tasks, a.seed)
        row = {
            "policy": f"{name} (reference: knows the true state)",
            "trained_on": trained_on,
            "planner": planner,
            "doormazes": G._version(),
            "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **r,
        }
        shares = ", ".join(f"{level} {v['solved']:.3f}" for level, v in r["levels"].items())
        print(f"{name}: {shares}", flush=True)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
