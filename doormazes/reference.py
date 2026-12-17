"""The references with the true state: the solver, and hand-written rules, on the grader's own task sets.

They read the agent's position and the walls directly, so they are not methods. The solver knows the maze and its
doors and is the ceiling: it solves every task in exactly 60 steps. The rules know only the walls of the cells that
they have come across, and show what a task takes: none of them gets far, even when told which button comes next.
They run in the grader's process, with the grader's tasks, physics and success rule, in a few seconds on a CPU.

    python -m doormazes.reference --split dev --out results.jsonl                  # the solver
    python -m doormazes.reference --split dev --rule all --out results.jsonl       # and every rule
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import grade as G
from . import tasks as T
from .rules import Solver, rules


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=sorted(G.SEEDS))
    ap.add_argument("--seed", type=int, default=None, help="score another task seed instead of a split")
    ap.add_argument("--tasks", type=int, default=G.N_TASKS)
    ap.add_argument("--rule", default="", help='a rule by its name in rules.rules(), or "all"; by default the solver')
    ap.add_argument("--out", default="", help="append the results as JSON lines to this file")
    a = ap.parse_args()
    known = rules()
    chosen = {"Solver": Solver} if not a.rule else known if a.rule == "all" else {a.rule: known[a.rule]}
    for name, make in chosen.items():
        r = score(make, a.split, n=a.tasks, seed=a.seed)
        row = {
            "policy": f"{name} (reference: knows the true state)",
            "trained_on": "nothing",
            "planner": "the solver's shortest way" if name == "Solver" else "a hand-written rule",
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
