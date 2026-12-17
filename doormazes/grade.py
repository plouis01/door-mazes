"""The grader: runs a method on a task set and scores it. The method runs in its own process.

The method only ever sees images: the goal image once per task, then the current image each step. It answers with
actions. The grader owns the mazes, the tasks and the success rule, so the method can't read the walls, the doors or
the goal, and can't change how it is judged.

Task sets (400 tasks per level, fixed seeds, so everyone grades on the same tasks):
  dev   for trying things as often as you like
  test  for the numbers you report; don't tune on it

A method is a module with a `make_policy(n_envs, device[, arg])` function (arg = `--policy-arg`, e.g. a checkpoint
path) returning an object with
    reset(goal_images)  -> None        goal_images: uint8 tensor [B,64,64,3] (CPU)
    act(images)         -> actions     images: uint8 [B,64,64,3] (CPU); actions: float [B,2] in [-1, 1]
Images are 64 x 64 RGB, 8 pixels per cell. An action moves the agent by up to 0.25 cells along each axis. The tasks of
all levels that are graded run as one batch, level after level: with all three, rows 0-399 have no door, 400-799 one
and 800-1199 two.

Every episode stops at the step limit (tasks.TIME_LIMIT = 90 steps), solved or not. A solved episode is over: its
agent stops, and the method's actions for it are ignored. If one `act` call takes longer than `--step-timeout` seconds,
or the whole run passes `--budget-s`, the episodes still running count as unsolved and the result says so. If the
method crashes, the run fails loudly. Actions that aren't finite numbers count as 0 (and are counted in the result). If
the method's process imports the benchmark's internals, the result lists them under "privileged".

The result gives, for each level, the share solved with a 95% Wilson interval, and how each task ended ("outcomes",
one character per task), so that two methods can be compared task by task on the same tasks.

    python -m doormazes.grade --policy doormazes.policies.do_nothing --split dev
    python -m doormazes.grade --policy mylab.policy --policy-arg ckpt.pt --split test --level one \\
        --trained-on "play 400k" --planner "CEM, 300 samples" --out results.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

from . import method_process as M
from . import tasks as T
from .maze import SIZE, Layout
from .render import PIXELS, Camera, picture

SEEDS = {"dev": 1001, "test": 1002}
N_TASKS = 400  # Per level.
# sha256 prefixes of the full sets, all three levels: a changed task generator shows up as a different digest.
DIGESTS = {"dev": "bfa715120426", "test": "4abb3fffa6c6"}

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def digest(task_sets: list[T.Tasks]) -> str:
    """A sha256 prefix of some task sets: their mazes, doors, buttons, starts and goals."""
    parts = [
        (x.layout.open, x.layout.doors.astype(np.int64), x.layout.buttons.astype(np.int64), x.start, x.target)
        for x in task_sets
    ]
    return hashlib.sha256(b"".join(part.tobytes() for some in parts for part in some)).hexdigest()[:12]


def task_set(split: str, level: str, n: int = N_TASKS, seed: int | None = None) -> T.Tasks:
    """The first n tasks of a level, of a split or of any seed.

    The dev and test sets are read from data/{split}.npz, so every machine grades the same tasks. Another seed is
    sampled on the spot: the first n tasks of a seed are the same whatever n is."""
    if seed is not None:
        return T.sample_tasks(n, T.LEVELS[level], seed)
    if n > N_TASKS:
        raise ValueError(f"the {split} set has {N_TASKS} tasks per level")
    with np.load(os.path.join(DATA, f"{split}.npz")) as f:
        layout = Layout(
            f[f"{level}_open"][:n], f[f"{level}_doors"][:n].astype(int), f[f"{level}_buttons"][:n].astype(int)
        )
        return T.Tasks(layout, f[f"{level}_start"][:n], f[f"{level}_target"][:n])


def goal_images(tasks: T.Tasks) -> np.ndarray:
    """uint8 (B, 64, 64, 3): the maze with the agent at the goal and all doors gone, as it is on arrival."""
    return picture(tasks.target, tasks.layout, np.full(len(tasks), 2 ** tasks.layout.doors.shape[1] - 1))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


# ---------------------------------------------------------------- the method's process


class PolicyProcess:
    def __init__(self, module: str, n_envs: int, device: str, size: int, arg: str | None = None):
        ctx = mp.get_context("spawn")
        self.flags = []
        self.obs = torch.zeros(n_envs, size, size, 3, dtype=torch.uint8).share_memory_()
        self.goal = torch.zeros_like(self.obs).share_memory_()
        self.act = torch.zeros(n_envs, 2, dtype=torch.float64).share_memory_()
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=M.policy_worker,
            args=(module, n_envs, device, arg, self.obs, self.goal, self.act, child),
            daemon=True,
        )
        self.proc.start()
        self._wait(timeout=600)  # Loading a model can take a while.

    def _wait(self, timeout: float) -> None:
        if not self.conn.poll(timeout):
            raise TimeoutError
        kind, payload = self.conn.recv()
        if kind == "error":
            raise RuntimeError("the method crashed:\n" + payload)
        self.flags = payload

    def call(self, cmd: str, timeout: float) -> None:
        self.conn.send((cmd, None))
        self._wait(timeout)

    def close(self) -> None:
        try:
            self.call("stop", 10)
        except Exception:
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


# ---------------------------------------------------------------- the run


def run(
    policy_module: str,
    split: str = "dev",
    levels: tuple[str, ...] = tuple(T.LEVELS),
    n: int = N_TASKS,
    device: str | None = None,
    step_timeout: float = 60.0,
    budget_s: float = 4 * 3600.0,
    time_limit: int = T.TIME_LIMIT,
    policy_arg: str | None = None,
    seed: int | None = None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sets = {level: task_set(split, level, n, seed) for level in levels}
    cameras = {level: Camera(tasks.layout) for level, tasks in sets.items()}
    judges = {level: T.Judge(tasks.target) for level, tasks in sets.items()}
    for tasks in sets.values():
        tasks.reset()
    policy = PolicyProcess(policy_module, sum(map(len, sets.values())), device, SIZE * PIXELS, policy_arg)
    stopped_by, bad_actions = None, 0
    t0 = time.perf_counter()
    try:
        policy.goal.copy_(torch.from_numpy(np.concatenate([goal_images(tasks) for tasks in sets.values()])))
        policy.call("reset", step_timeout)
        for t in range(time_limit):
            seen = [cameras[level](tasks.position, tasks.scene) for level, tasks in sets.items()]
            policy.obs.copy_(torch.from_numpy(np.concatenate(seen)))
            try:
                policy.call("act", step_timeout)
            except TimeoutError:
                stopped_by = f"one step took over {step_timeout} s (at step {t})"
                break
            actions = policy.act.numpy().copy()
            bad_actions += int((~np.isfinite(actions)).sum())
            actions = np.clip(np.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0), -1, 1)
            for level, part in zip(sets, np.split(actions, np.cumsum([len(x) for x in sets.values()])[:-1])):
                # Solved episodes are over: their agent stops and nothing more is judged.
                sets[level].step(part, ~judges[level].solved)
                judges[level].update(sets[level].position)
            if all(judge.solved.all() for judge in judges.values()):
                break
            if time.perf_counter() - t0 > budget_s:
                stopped_by = f"run budget of {budget_s} s used up (at step {t + 1})"
                break
    finally:
        policy.close()
    r = summarize(
        judges, split if seed is None else f"seed {seed}", digest(list(sets.values())), time_limit, stopped_by
    )
    r.update(elapsed_s=round(time.perf_counter() - t0, 1), privileged=policy.flags, nonfinite_actions=bad_actions)
    return r


def summarize(
    judges: dict[str, T.Judge], split: str, task_digest: str, time_limit: int, stopped_by: str | None
) -> dict:
    levels = {}
    for level, judge in judges.items():
        k, n = int(judge.solved.sum()), len(judge.solved)
        levels[level] = {
            "tasks": n,
            "solved": round(k / n, 3),
            "ci95": wilson(k, n),
            "steps_to_solve_median": float(np.median(judge.solved_at[judge.solved])) if k else None,
            "outcomes": "".join("01"[int(s)] for s in judge.solved),
        }
    return {
        "split": split,
        "task_set": task_digest,
        "levels": levels,
        "time_limit": time_limit,
        "stopped_early": stopped_by,
    }


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("doormazes")
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="module with make_policy(n_envs, device[, arg])")
    ap.add_argument("--policy-arg", default=None, help="passed to make_policy, e.g. a checkpoint path")
    ap.add_argument("--split", default="dev", choices=sorted(SEEDS))
    ap.add_argument("--level", default="all", choices=["all", *T.LEVELS], help="doors per maze (default: all levels)")
    ap.add_argument("--seed", type=int, default=None, help="grade on another task seed instead of a split")
    ap.add_argument("--tasks", type=int, default=N_TASKS, help="first N tasks of each level (report full-set numbers)")
    ap.add_argument("--device", default=None, help="passed to make_policy (default: cuda if available)")
    ap.add_argument("--step-timeout", type=float, default=60.0)
    ap.add_argument("--budget-s", type=float, default=4 * 3600.0)
    ap.add_argument("--trained-on", default="", help='what the method learned from, e.g. "play 400k"')
    ap.add_argument("--planner", default="", help='how the method chooses actions, e.g. "CEM, 300 samples, 30 rounds"')
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="", help="append the result as one JSON line to this file")
    a = ap.parse_args()
    levels = tuple(T.LEVELS) if a.level == "all" else (a.level,)
    r = run(
        a.policy, a.split, levels, a.tasks, a.device, a.step_timeout, a.budget_s, policy_arg=a.policy_arg, seed=a.seed
    )
    r = {
        "policy": a.policy,
        "policy_arg": a.policy_arg,
        "trained_on": a.trained_on,
        "planner": a.planner,
        "note": a.note,
        "doormazes": _version(),
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **r,
    }
    shown = {**r, "levels": {k: {**v, "outcomes": "..."} for k, v in r["levels"].items()}}
    print(json.dumps(shown, indent=1), flush=True)
    if r["privileged"]:
        print(f"warning: the method imported the benchmark's internals: {r['privileged']}", file=sys.stderr)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
