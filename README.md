<h1 align="center">Door Mazes</h1>

<p align="center">
  <strong>A world-model benchmark that memory can't solve.</strong><br>
  Every task is a maze that the model has never seen, and its doors open only from buttons elsewhere.
</p>

<p align="center">
  <a href="https://github.com/plouis01/door-mazes/actions/workflows/ci.yml"><img src="https://github.com/plouis01/door-mazes/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/plouis01/door-mazes/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10 or newer"></a>
  <a href="https://github.com/plouis01/door-mazes/blob/main/doormazes/maze.py"><img src="https://img.shields.io/badge/physics-NumPy%2C%20no%20GPU-f47230" alt="The physics is NumPy and needs no GPU"></a>
  <a href="https://github.com/plouis01/door-mazes/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-101828" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="#in-short"><strong>In short</strong></a> &middot;
  <a href="#quick-start"><strong>Quick start</strong></a> &middot;
  <a href="#the-task"><strong>The task</strong></a> &middot;
  <a href="#results"><strong>Results</strong></a> &middot;
  <a href="#write-a-policy"><strong>Write a policy</strong></a><br>
  <a href="#the-training-data"><strong>The training data</strong></a> &middot;
  <a href="#what-memory-can-do"><strong>What memory can do</strong></a> &middot;
  <a href="#limits"><strong>Limits</strong></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/two-doors-dark.gif">
    <img src="assets/two-doors-light.gif" width="760" alt="Animation of one task, a maze with two closed doors, tried in two ways. Left, copying the training data: the agent walks up to the wall beside the goal and stays stuck there, because the door is closed. Right, a world model with a search: the agent steps on the yellow button, goes through the yellow door to the blue button, comes back through the blue door and reaches the goal in 53 steps.">
  </picture>
</p>

<p align="center"><sub>A task with two doors, tried in two ways. Left, copying the training data: the agent gets stuck beside the
goal, whose door is closed.<br>Right, the world model B: it presses both buttons and gets there. It solves 34% of these
tasks, or 60% when trained with another seed, and copying none.</sub></p>

World models are scored by how often they reach a goal in a small simulated world. Memory can earn that score: in LeWM's
four worlds, copying actions from the training data solves 99.4% to 100% of the tasks, as
[wmaudit](https://github.com/plouis01/wmaudit) shows. Door Mazes is built so that memory can't. Every task is a new
maze, and the training data is aimless play in 40 other mazes. Some ways are closed by doors, and each door opens only
when the agent steps on its button, at least 3 cells away. A model has to learn from the play how this world works, and
then plan.

This is version 0.1. It comes with a grader, fixed task sets, the play data, an exact solver, baselines that copy the
play or plan with the true physics, and three small world models, with the code that trains them and two planners: a
search, and LeWM's.

## In short

- **Memory solves almost none of it.** Copying pieces of the play, moved, turned and mirrored to where the agent is,
  solves at most 1% of a level, and [wmaudit's copying](#what-memory-can-do) solves nothing at all. Told which button
  comes next, copying solves at most 8.5%. The pieces aren't the problem: with a planner that says where to go next,
  they solve every task. What the play doesn't give away is the plan.
- **Looking a few cells ahead doesn't help either.** A walker that sees the walls up to 2 cells away, remembers what it
  has seen and is told which button comes next solves none of the tasks: those that it solves were left out. No
  hand-written rule solves more than 10% of a level.
- **A world model has to learn what a button does.** Trained on the play alone, from images, a small map model with a
  search solves 90% of the level without doors, but 6% with one door and 0.5% with two. Told which button comes next,
  it solves most of them, so it lacks the rule of the buttons, not the plan. With a second predictor that looks across
  the whole map, it solves 97.8%, 66.5% and 34.3%.
- **One training isn't enough.** Trained again with nothing changed but the seed, that model solves 99.3%, 82.5% and
  60.3%. So between two models that were trained once each, a gap of 25 points can be the luck of the training.
- **The same model scores 98% or 0%, depending on its planner.** On the level without doors, the best of them, B, solves
  97.8% with a search over the cells that it imagines. With LeWM's planner and LeWM's own settings, it solves none of
  the 1,200 tasks, with doors or without. So every result says how the method plans.
- **It runs on a laptop.** Grading a policy on all 1,200 dev tasks takes under 20 seconds on a laptop's CPU, plus the
  policy's own time. The play data takes under a second, and comes out the same, bit for bit, on a Mac, Linux and
  Windows.

## Quick start

You need Python 3.10 or later, NumPy and PyTorch. Nothing needs a GPU:

```bash
pip install git+https://github.com/plouis01/door-mazes
```

```bash
python -m doormazes.grade --policy doormazes.policies.random_moves --split dev
```

That grades random moves on the 1,200 tasks of the dev set in under 20 seconds, and prints the share solved on each
level, with a 95% interval. Random moves solve none of them. This makes the training data, 2,000 episodes of play:

```bash
python -m doormazes.play --out play.pt
```

To watch a world model find its way through doors, grade the best of the three that come with the benchmark, B, on the
first 20 tasks of the level with one door:

```bash
python -m doormazes.grade --policy doormazes.baselines.search --policy-arg B \
    --level one --tasks 20 --step-timeout 3600
```

It solves 14 of them, the same 14 as in the run behind the [results](#results). Its search is slow. On a laptop
with an M2, this took 81 seconds on the GPU (add `--device mps`) and 9 minutes on the CPU, with the same 14.

## The task

<p align="center">
  <img src="assets/tasks.png" width="480" alt="One task of each level, from top to bottom: no door, one door, two doors. Left, the first image of the task. Middle, the goal image: the agent at the goal and no doors left. Right, the way the solver takes, by way of the buttons.">
</p>

<p align="center"><sub>One task of each level: no door, one door, two doors. Left, what the model sees first. Middle, the
goal image.<br>Right, the solver's way. Each door opens only once the agent has stepped on the button of its
colour.</sub></p>

| | |
|---|---|
| Maze | 8 × 8 cells with walls between them, a new random maze for every task, with one way between any two cells. Positions are in cells. |
| Doors | None, one or two, by level. A closed door stops the agent like a wall. Its button is a square of the same colour, blue or yellow, in a cell at least 3 cells from the door. As soon as the agent's centre is in that cell, the button and its door are gone for good. Every door has to be opened on the way to the goal, and costs a detour. |
| Images | 64 × 64 RGB, 8 pixels per cell: white floor, black walls, a red agent, doors and buttons in colour. The goal image shows the agent at the goal and no doors left. |
| Action | A move of up to 0.25 cells along each axis, in [-1, 1]² × 0.25. The agent is a disc of radius 0.2 cells that slides along walls. |
| Success | The agent's centre within 0.5 cells of the goal's at the end of a step |
| Time limit | 90 steps. The solver takes exactly 60 on every task, the ways to the buttons included, so the levels differ in nothing but the doors. |
| Task sets | `dev` and `test`, 400 tasks per level each, shipped as files in `doormazes/data` so that every machine grades the same tasks. They were drawn from seeds 1001 and 1002. |
| Score | The share solved on each level, with a 95% Wilson interval, and how every task ended |

Tune on `dev` and report `test`, ideally running `test` once per method. Both sets are public, so keeping `test` clean
is up to you.

<details>
<summary><strong>How the tasks are chosen,</strong> and the physics</summary>
<br>

`tasks.py` draws a maze and a goal, puts each door somewhere on the way to the goal, and each button in a random cell
far enough from its door. A task starts in a cell from which the solver takes exactly 60 steps, every door is needed,
and opening it is a detour. Then it leaves out every task that a short-sighted walker solves in time: one that sees the
walls up to 2 cells away, remembers what it has seen, and is told which button comes next, also if it goes against its
judgement at the first, second, third or fourth fork of each part of the way. Each maze gives one task at most. Of the
tasks that fit a level, 20% are kept with no door, 8% with one door and 5% with two.

`maze.py` is plain NumPy in float64. Two substeps per step keep the agent from ever jumping a wall, and a post on every
corner of a cell keeps it from cutting corners. `doormazes/tests/test_maze.py` checks that the agent only ever crosses
sides that are open at the time.

</details>

## Results

The share of the dev set solved, 400 tasks per level, in 90 steps:

| Method | Learned from | No door | One door | Two doors |
|---|---|---|---|---|
| Do nothing, random moves (`policies`) | nothing | 0.000 | 0.000 | 0.000 |
| Copying the play, as recorded or moved, turned and mirrored ([wmaudit](#what-memory-can-do)) | play | 0.000 | 0.000 | 0.000 |
| Best hand-written rule, told which button comes next (`reference.py --rule all`)\* | nothing | 0.075 | 0.085 | 0.095 |
| Copying pieces of play, moved, turned and mirrored, told which button comes next (`--baseline copying`) | play | 0.010 | 0.030 | 0.085 |
| Shooting with the true physics, 24 steps ahead, told which button comes next (`--baseline shooting`) | nothing | 0.010 | 0.040 | 0.035 |
| A: a map world model, with a search (`baselines.search`, `A`)† | play | 0.897 / 1.000 | 0.060 / 0.065 | 0.005 / 0.003 |
| A, trained on to draw the frames, with a search (`A-draws`)† | play | 0.985 / 0.993 | 0.050 / 0.068 | 0.003 / 0.003 |
| B: the same, plus a predictor that looks across the whole map, with a search (`B`)† | play | 0.978 / 0.993 | 0.665 / 0.825 | 0.343 / 0.603 |
| B, with LeWM's planner instead of the search (`baselines.cem`, `B`) | play | 0.000 | 0.000 | 0.000 |
| The same search with perfect predictions (`--baseline perfect`) | nothing; it knows the physics | 1.000 | 1.000 | 1.000 |
| Solver (`reference.py`) | nothing; it knows the maze | 1.000 | 1.000 | 1.000 |

So the level without doors is the control: a model that fails it can't plan, or can't see. The doors set the models
apart: B solves 60.5 and 33.8 points more than A on the two door levels, and 76 and 60 points more when both are trained
with the other seed. That is far more than chance can explain on 400 tasks. But the seed matters too: it alone makes 16
and 26 points of difference to B. On the test set, each world model with the search solved about as many tasks as on the
dev set. LeWM's planner was run on the dev set only, with the B of seed 0.

\* It knows the walls of the cells that it has come through, and someone has planned the order of the buttons for it.
The best of 16 rules on each level, and no rule is the best on all three: on dev, greedy towards the goal, else follow
the left wall (no door, one door) or the right wall (two doors), and on test the same with the other wall. Without being
told which button comes next, no rule solves more than 1.8% of a level with doors, on either set.

† Trained twice, with seeds 0 and 1: both scores, in this order. This repository has the models of seed 0, the search,
and the code that trains them. [More about them](#the-world-models) is below.

<details>
<summary><strong>Running the baselines,</strong> and what each of them does</summary>
<br>

The rules and the baselines read the agent's true position and the true walls, so they aren't methods. They run in the
grader's own process, and with `--out` they write how every task ended, like the grader:

```bash
python -m doormazes.reference --split dev --rule all
```

```bash
python -m doormazes.reference --split dev --baseline copying
```

The other baselines are `shooting`, `perfect`, `told` and `seen`, and `--level one` runs one level alone.

- **`copying`** takes all recorded pieces of up to 100 steps whose way fits the walls here, in all 8 ways to turn and
  mirror them. It picks the one that would end closest to the goal, plays its first 3 actions, and looks again. It does
  so in five ways: alone, at an extra cost for each time that the agent has been in the cell where a piece ends, both
  also told which button comes next, and with a planner that says which cell to go to next. The table has the strongest
  of them without that planner. Alone, it solves 0.010, 0.000 and 0.000 of the dev set. All five take about 20 minutes
  on a laptop.
- **`shooting`** plans like LeWM and PLDM, with the cross-entropy method: 10 rounds of 1,000 sequences of actions, 24
  steps ahead, each round drawn around the 20 that ended nearest to the goal, and a new plan every 4 steps. Its model
  is the true physics, and "nearest" is the straight line to the goal. Not told which button comes next, it solves
  0.010, 0.000 and 0.000 of the dev set. Both take up to half an hour per level.
- **`perfect`** is the search of the world models with the true physics in place of a model. It takes about a minute.
- **`told`** and **`seen`** are controls for a world model, `--model A` or another one, with `--device` for where it
  runs. Their numbers are [below](#the-world-models), on the first 100 tasks of each level (`--tasks 100`).

</details>

<details>
<summary><strong>The test set,</strong> and the 95% intervals</summary>
<br>

The dev set, with 95% Wilson intervals:

| Method | No door | One door | Two doors |
|---|---|---|---|
| Do nothing, random moves | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Best hand-written rule, told which button comes next\* | 0.075 (0.053–0.105) | 0.085 (0.061–0.116) | 0.095 (0.070–0.128) |
| Copying pieces of play, told which button comes next | 0.010 (0.004–0.025) | 0.030 (0.017–0.052) | 0.085 (0.061–0.116) |
| Shooting with the true physics, told which button comes next | 0.010 (0.004–0.025) | 0.040 (0.025–0.064) | 0.035 (0.021–0.058) |
| A, training seed 0 | 0.897 (0.864–0.924) | 0.060 (0.041–0.088) | 0.005 (0.001–0.018) |
| A, training seed 1 | 1.000 (0.990–1.000) | 0.065 (0.045–0.094) | 0.003 (0.000–0.014) |
| A-draws, training seed 0 | 0.985 (0.968–0.993) | 0.050 (0.033–0.076) | 0.003 (0.000–0.014) |
| A-draws, training seed 1 | 0.993 (0.978–0.997) | 0.068 (0.047–0.096) | 0.003 (0.000–0.014) |
| B, training seed 0 | 0.978 (0.958–0.988) | 0.665 (0.617–0.709) | 0.343 (0.298–0.390) |
| B, training seed 1 | 0.993 (0.978–0.997) | 0.825 (0.785–0.859) | 0.603 (0.554–0.649) |
| B, training seed 0, with LeWM's planner | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| The same search with perfect predictions | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |
| Solver | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |

The test set, the same way, without LeWM's planner. On every level, each world model with the search solved about as
many test tasks as dev tasks: the smallest of the 18 p-values is 0.03 in Fisher's exact test, and 0.55 after Holm's
correction.

| Method | No door | One door | Two doors |
|---|---|---|---|
| Do nothing, random moves | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Best hand-written rule, told which button comes next\* | 0.080 (0.057–0.111) | 0.083 (0.059–0.114) | 0.090 (0.066–0.122) |
| Copying pieces of play, told which button comes next | 0.005 (0.001–0.018) | 0.018 (0.009–0.036) | 0.077 (0.055–0.108) |
| Shooting with the true physics, told which button comes next | 0.015 (0.007–0.032) | 0.037 (0.023–0.061) | 0.015 (0.007–0.032) |
| A, training seed 0 | 0.900 (0.867–0.926) | 0.065 (0.045–0.094) | 0.000 (0.000–0.010) |
| A, training seed 1 | 0.985 (0.968–0.993) | 0.095 (0.070–0.128) | 0.003 (0.000–0.014) |
| A-draws, training seed 0 | 0.988 (0.971–0.995) | 0.075 (0.053–0.105) | 0.000 (0.000–0.010) |
| A-draws, training seed 1 | 1.000 (0.990–1.000) | 0.095 (0.070–0.128) | 0.005 (0.001–0.018) |
| B, training seed 0 | 0.965 (0.942–0.979) | 0.672 (0.625–0.717) | 0.330 (0.286–0.378) |
| B, training seed 1 | 0.995 (0.982–0.999) | 0.820 (0.779–0.855) | 0.608 (0.559–0.654) |
| The same search with perfect predictions | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |
| Solver | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |

</details>

### The world models

The three world models learn from the play alone and see only images. Each was trained twice, with seeds 0 and 1, on a
laptop's GPU, and `doormazes/baselines/train.py` is how. Numbers that don't name a seed are those of seed 0, whose
models are in this repository.

- **A** is a map model with a place for each cell (254,000 parameters, 71 minutes of training). Its predictor looks at
  each place and its neighbours, so it can't foresee that a door far away opens. Told which button comes next, it solves
  0.930, 0.900 and 0.960 of the first 100 dev tasks of each level: it lacks the rule of the buttons, not the plan.
- **A, trained on to draw the frames** is A after 2,000 more steps in which it also learns to draw the frames from its
  maps, so that its maps keep the colours of doors and buttons.
- **B** adds to it a small predictor that sums up the whole map (87,000 parameters, 51 minutes). It learns from the
  thousandth of the play's steps in which the image changes most, which are found from the frames alone. It isn't told
  what doors and buttons are, nor which belong together, but it was designed knowing that something far from the agent
  can change.

All three plan with the same breadth-first search over the cells that they imagine. Because it tries thousands of
imagined steps, it doubts what the model imagines: it believes that the agent can go through a side of a cell, or that
a door has opened, only if at least 2 of the steps that tried it, and 40% of them, agree. Without that doubt, one false
alarm opens a door in its imagination, and it plans through a door that is still closed. The solver and the search with
perfect predictions show that every task can be solved in time. Seen through B, perfect predictions still solve 1.000,
0.980 and 0.990 of the first 100 dev tasks of each level, so B's eyes aren't what holds it back.

The seed of the training matters a lot. The settings, the play and the search were the same both times. Yet of the 800
dev and test tasks without doors, A solves 719 with seed 0 and 794 with seed 1. B solves 535 and 658 of those with one
door, and 269 and 484 of those with two (McNemar's exact test, p < 0.001 for all three, after Holm's correction for the
nine comparisons of three models on three levels).

The planner matters as much as the model. LeWM's is in this repository too (`doormazes/baselines/cem.py`), with LeWM's
own settings: it tries random sequences of 25 actions, and goes on from those after which the model's map is most like
that of the goal image. With it, B solves none of the 1,200 dev tasks, where the search solves 97.8%, 66.5% and 34.3%
of the three levels. LeWM uses these settings for goals 25 steps ahead, and here they are 60 steps away, at least 17
cells. But planning 60 steps ahead (`horizon=60` in `CEM`) doesn't help either: B still solves none of the first 100 dev
tasks without doors. With LeWM's settings, it does reach goals that are 2 cells away. To B, though, places 3 to 8 cells
from a goal all look about equally unlike it, so from afar this planner can't tell which way leads closer.
`doormazes/tests/test_cem.py` shows both. That is a result for B. It says nothing about LeWM's own model, which hasn't
been tried on Door Mazes yet.

<details>
<summary><strong>Training the world models</strong></summary>
<br>

```bash
python -m doormazes.baselines.train --out runs/seed-1 --seed 1
```

This makes the play and trains the three models on it, each from the one before: A, A-draws and B. On an M2 laptop, it
takes about 2.5 hours and 4.5 GB of the GPU's memory. If it was interrupted, the same command goes on with the first
model that isn't finished. Each model becomes a checkpoint in the folder, which the search takes by its path, such as
`--policy-arg runs/seed-1/B.npz`.

`train.py` has what all of them learn, and `second.py` how B learns what is far away. The command above trained the
models of seed 1. Those of seed 0 are older: `train.py` and `second.py` are a rewrite of the code that trained them,
with the same settings. From the same start, the two versions give the same weights to the last bit. That was checked on
a CPU with 40 episodes of the play, for the first 10 steps of each of the three trainings and for what comes after them,
and on the laptop's GPU with all of the play, for the first 30 steps of A. With another seed, or on another machine,
expect other weights, and other scores.

</details>

<details>
<summary><strong>Running the world models,</strong> and how close a run comes to the results</summary>
<br>

`doormazes/baselines` holds the three models of seed 0, each a plain `.npz` file of about 1 MB, and the search, as a
policy for the grader. `--policy-arg` is `A`, `A-draws` or `B`:

```bash
python -m doormazes.grade --policy doormazes.baselines.search --policy-arg B --split dev \
    --step-timeout 3600 --trained-on "play 400k" \
    --planner "breadth-first search over imagined cells, 8,000 states"
```

LeWM's planner runs the same way, one level at a time:

```bash
python -m doormazes.grade --policy doormazes.baselines.cem --policy-arg B --split dev --level none \
    --step-timeout 7200 --trained-on "play 400k" \
    --planner "LeWM's: cross-entropy method, distance of latent states"
```

It plans every 25 steps, and each time it imagines 117,000 steps of the model per task. That took about an hour and a
half per level on the GPU of a laptop (an M2), so all three at once would take longer than the 4 hours that the grader
allows by default (`--budget-s`). `doormazes/tests/test_cem.py` compares its plans, number for number, with the loop of
stable-worldmodel 0.0.5, which LeWM's evaluation uses.

Every 12 steps, the search plans for all tasks, 20 at a time. For 1,200 tasks, one such step can take many minutes, so
it needs a much longer `--step-timeout` than the default. On the GPU of a laptop (an M2), all 1,200 tasks of a set took
23 to 28 minutes with A or A-draws and 69 to 96 with B, which imagines many more states once something has changed.
Besides the weights, a checkpoint holds what else the search needs, found from the play after training, without true
positions: how to turn the model's own frame of reference into cells of its map, and how much a place far from the agent
has to change for the search to notice.

All scores of the world models in the results are from this grader. Those of seed 0 had been scored before, with the
code in which this benchmark was first built. There, the search drew its own images from the true state, rounding them
twice, and planned only for the tasks that weren't solved yet. Through the grader, it gets images rounded once, and it
can't tell which tasks are solved, so it plans for all of them. That made little difference: of the 7,200 dev and test
tasks of the three models, 39 ended differently, and no score changed by more than 3 of 400 tasks.

What also changes outcomes is which tasks are searched together. The search tries steps 1,024 at a time, for all 20
tasks of a group together, and after each part it believes what enough of the steps tried so far agree on. Where those
parts end depends on the other tasks of the group, and so can what it believes. A full run groups each level's tasks 20
by 20, in order, so grade a multiple of 20 tasks per level to get the outcomes of the results. Graded on their own on a
laptop's GPU, B's first 20 dev tasks with one door and with two ended task for task as in the full run. Graded with
`--tasks 10`, which groups them otherwise, 7 of the 30 tasks (the first 10 of each level) ended differently, though B
solved about as many: 10, 8 and 5 of 10, against 10, 7 and 5. The hardware made no difference: the laptop's CPU and its
GPU ended all 30 the same way.

</details>

## Write a policy

A policy is any Python module with a `make_policy(n_envs, device)` function, which can take a third argument such as a
checkpoint path. It gets the goal images once and the current images at every step, and returns actions:

```python
# mylab/policy.py
import torch


class Policy:
    def __init__(self, n_envs, device, ckpt=None):
        self.n = n_envs

    def reset(self, goal_images):  # uint8 [B, 64, 64, 3], once at the start
        self.goal = goal_images

    def act(self, images):  # uint8 [B, 64, 64, 3], every step
        return torch.zeros(self.n, 2)  # float [B, 2] in [-1, 1]


def make_policy(n_envs, device, arg=None):
    return Policy(n_envs, device, arg)
```

```bash
python -m doormazes.grade --policy mylab.policy --policy-arg ckpt.pt --split dev
```

```bash
python -m doormazes.grade --policy mylab.policy --policy-arg ckpt.pt --split test \
    --trained-on "play 400k" --planner "CEM, 300 samples, 30 rounds, 25 steps ahead" \
    --out results.jsonl
```

The tasks of all levels run as one batch of 1,200, level after level: rows 0–399 have no door, 400–799 one and
800–1199 two. `--level one` grades one level alone. The policy runs in a process of its own and gets only images. If
that process imports the benchmark's internals (its mazes, tasks, rules, renderer, play data, grader or solver), the
result lists them under `"privileged"`.

**Say how your method plans.** The same model can score anywhere from 0 to 98% depending on its planner. So every result
says what the method learned from (`--trained-on`) and how it chooses actions (`--planner`). The result also has every
task's outcome, one character per task, so that two methods graded on the same tasks can be compared task by task, with
McNemar's test, which tells smaller differences apart than comparing the two shares.

**Train more than once if you can,** and give the score of every training. With two doors, the same recipe took B to
34% with one seed and to 60% with another.

[`doormazes/baselines/search.py`](https://github.com/plouis01/door-mazes/blob/main/doormazes/baselines/search.py) is a
complete example: a world model loaded from a checkpoint, with a planner that sees nothing but images.

## The training data

```bash
python -m doormazes.play --out play.pt  # 2,000 episodes × 200 steps, about 7 MB
```

An agent wanders at random through 40 mazes, 50 episodes in each. Each action is uniform in [-1, 1]² and held for 1 to
8 steps. Every episode has two doors and their buttons in new places, so the walls repeat across episodes and the doors
don't. The agent walks into a button in 379 of the 2,000 episodes, 395 times in all, which is about one step in a
thousand. The play has digest `e8a9b761eee2`, and the command tells you whether yours matches. The first 500 episodes
are the 100k-step size, and still cover all 40 mazes.

The file holds positions, actions, which doors are open, and the mazes. To get frames, draw them with the grader's own
renderer:

```python
import torch

from doormazes.play import frames  # Fine for training; keep it out of the graded policy.

# position [E, 201, 2], action [E, 200, 2], scene [E, 201], open, door and button
arrays = torch.load("play.pt")["arrays"]
images = frames(arrays, 0)  # uint8 [201, 64, 64, 3], the first episode
```

## What memory can do

[wmaudit](https://github.com/plouis01/wmaudit) runs policies that learn nothing on a benchmark's own tasks. Its lookups
copy the play: they find the piece of play that starts nearest to where the agent is and ends nearest to the goal, play
its first recorded action, and look again after every step. They compare frames in two ways: by the agent's position
together with the maze's open sides and the doors and buttons that are left, or by the position alone, so that moves
recorded in another maze match at the same place. The lookup with moved pieces also shifts pieces of play by whole
cells, turns them by quarter turns and mirrors them, to wherever the agent is. On the dev set, with 2,000 episodes of
play (402,000 frames) and 90 steps per task:

| Level | Do nothing | Random actions | Straight to the goal | Copying | Copying moved pieces | Solver | Solution in the play | Flags |
|---|---|---|---|---|---|---|---|---|
| No door | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | none |
| One door | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | none |
| Two doors | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | none |

"Copying" is the better of the two lookups; both solve 0.0%. "Solution in the play" counts the tasks that some recorded
piece solves, as it was recorded or moved. None of wmaudit's checks flags a problem: of 400 recorded pieces per level
moved to a start and tried, 81.0%, 75.8% and 73.5% went where the maze's symmetry says they should, well above the 40%
that wmaudit asks for.

This was made with wmaudit 0.4.0. The adapter that shows it this benchmark is `doormazes/audit.py`, and this repeats the
audit of one level, which takes more than an hour on a laptop:

```bash
pip install "doormazes[audit] @ git+https://github.com/plouis01/door-mazes"
```

```bash
wmaudit doormazes.audit:two --seeds 1001  # 1001 is the dev set, 1002 the test set. Also :none and :one.
```

The lookups look only at the true state, so they know more than a model that sees images. A score of 0% doesn't prove
that no memory could help, but the pieces are there: the copying policy of the results solves every task once a planner
tells it where to go next.

## Limits

- Each world model was trained only twice. That shows that the seed matters, but not what a typical training scores.
  With doors, though, the worse B solves far more than the better A.
- The models of seed 1 aren't in this repository, only the command that trained them (see
  [the world models](#the-world-models)). On another machine, it can give models that score differently.
- The test set isn't fresh for the three world models: those of seed 0 played it twice and those of seed 1 once, after
  the settings were chosen.
- The search's settings were chosen on other tasks, the first 100 of each level of seed 100, never on the dev or test
  sets.
- How a world model's search ends a task can depend on the other tasks that it searches with (see
  [the world models](#the-world-models)). Compare shares, or outcomes task by task between runs that grade the same
  tasks.
- Drawing tasks again from a seed (`--seed`) gives the same mazes on any machine, but on another kind of CPU, starts and
  goals can differ in their last bits. That is why the dev and test sets ship as files.

## Related work

- [PLDM](https://arxiv.org/abs/2502.14819) learns latent dynamics from reward-free data and plans with them, also in
  maze layouts that it hasn't seen. Door Mazes asks the same of a model, and adds doors that open from buttons
  elsewhere.
- [JEPA Dojo](https://github.com/halcdev/jepa-dojo) is a series of benchmarks for JEPA world models, starting with
  Push-T Pro. The grader, its policy interface and the layout of this package follow JEPA Dojo's.
- [wmaudit](https://github.com/plouis01/wmaudit) audits goal-reaching benchmarks for world models. Door Mazes passes all
  of its checks.
- [LeWM](https://arxiv.org/abs/2603.19312) is a JEPA world model that plans with the cross-entropy method.
  `doormazes/baselines/cem.py` is that planner, for the world models here.

## Contribute

Is a number here wrong, or do you have a model to add to the results? Please open an issue. To change the code, install
it from a clone and run the tests, which take a few minutes on a laptop's CPU:

```bash
pip install -e ".[test,audit]"
```

```bash
pytest
```

## Cite

```bibtex
@software{doormazes,
  title  = {Door Mazes: a world-model benchmark that memory can't solve},
  author = {{Door Mazes contributors}},
  url    = {https://github.com/plouis01/door-mazes},
  year   = {2026}
}
```

## Licence

[MIT](https://github.com/plouis01/door-mazes/blob/main/LICENSE). Parts of the grader and of the commands, the trivial
policies and the grader's tests are adapted from [JEPA Dojo](https://github.com/halcdev/jepa-dojo). Its licence is MIT
as well, and asks that [its copyright
notice](https://github.com/plouis01/door-mazes/blob/main/doormazes/LICENSE-jepa-dojo) stays with them.
