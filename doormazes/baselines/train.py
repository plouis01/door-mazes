"""Train the world models of the results on the play: A, then A-draws from A, then B from A-draws.

    python -m doormazes.baselines.train --out runs/seed-1 --seed 1 --device cuda

They see only the frames and actions of the play, and learn four things at once: to predict the latent states of later
frames, to tell the actions from the latent states before and after them, to let every number of a latent state vary,
and to let each vary on its own. The last two keep the latent states from all becoming the same, as in PLDM. A-draws
learns for a while longer, and also to draw the frames from its latent states. From the start, that would make it learn
far more slowly. B gets a second predictor on top, see `second.py`. At the end, each model learns anew to tell where the
agent is, also in what it imagines, see `keep_track`.

Ten times on the way, this prints how far the predictions are off in 40 mazes that no model has learned from. That
takes a probe, which learns to read the agent's true position out of a latent state. It teaches the model nothing: its
gradients stop at its input, and only count when the gradients of all parts are clipped together.

Into the folder go a checkpoint of each model for the search (`A.npz`, see `world.save`) and the model as it was before
it learned where the agent is (`A.pt`), from which the next one starts. If the training was interrupted, the same
command goes on with the first model that isn't finished.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ..play import generate
from . import world as W
from .frames import Frames
from .learner import LOOKS, Learner, describe, grown, losses
from .search import SPEED, Mind, places
from .second import rare_steps, rare_turned, train_second
from .world import SIZE, STRIDE, Shape, World, in_parts

WEIGHTS = {"missed": 1.0, "action": 1.0, "variance": 1.0, "covariance": 0.1, "probe": 1.0, "drawn": 10.0}
STEPS = {"A": 10_000, "A-draws": 2_000, "B": 8_000}  # Of training, for each model. Each starts from the one before.
UNSEEN = {"episodes": 400, "seed": 77}  # Play in other mazes, to measure the models in.


def train(world: Learner, data: Frames, unseen: Frames, steps: int, rate: float, seed: int, batch: int = 128) -> None:
    """Train a model on `batch` windows of the play at a time."""
    rng, best = torch.Generator().manual_seed(seed), torch.optim.AdamW(world.parameters(), rate, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, steps, pct_start=0.05, cycle_momentum=False)
    print(f"{sum(x.numel() for x in world.parameters()):,} parameters", flush=True)
    began, every, sums = time.time(), max(1, steps // 10), {}
    for step in range(1, steps + 1):
        images, *rest = data.windows(batch, rng, LOOKS)
        states = world.encode(images.flatten(0, 1)).unflatten(0, images.shape[:2])
        terms = losses(world, states, *rest, images if world.draws else None)
        best.zero_grad(set_to_none=True)
        sum(WEIGHTS[term] * value for term, value in terms.items()).backward()
        if torch.nn.utils.clip_grad_norm_(world.parameters(), 1.0).isfinite():
            best.step()
        plan.step()
        for term, value in terms.items():
            sums[term] = sums.get(term, 0) + value.detach()
        if step % every == 0:
            means = ", ".join(f"{term} {value.item() / every:.3f}" for term, value in sums.items())
            print(f"{step} ({time.time() - began:.0f} s): {means}", flush=True)
            print(f"  unseen mazes: {describe(world, unseen)}", flush=True)
            sums = {}


def keep_track(world: Learner, data: Frames, windows: int = 4000, steps: int = 6000, rate: float = 2e-3) -> None:
    """Teach a finished model to tell where the agent is in what it imagines as well as in frames. The search asks it
    that all the time, but in its training it only ever sees frames there. So it learns to say of the state that it has
    imagined for a frame what it says of the frame itself. Nothing else in the model changes, and it is told no
    positions."""
    looks, parts, rng = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48), [], torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(windows // 100):
            images, actions, _ = data.windows(100, rng, looks)
            seen = in_parts(world.encode, images.flatten(0, 1)).unflatten(0, images.shape[:2])
            there, here = world.place(seen.flatten(0, 1)).unflatten(0, seen.shape[:2]), seen[:, 0]
            parts.append((here.half(), there[:, 0]))
            for step in range(1, looks[-1] + 1):
                here = world.predict(here, actions[:, step - 1])
                if step in looks:
                    parts += [(x.half(), there[:, looks.index(step)]) for x in (here, seen[:, looks.index(step)])]
    states, told = (torch.cat(x) for x in zip(*parts))
    # From where it measures places does not matter. It has learned to do so from far outside. That would be hard to
    # learn again, so from now on the mean place is the middle of the map. One step of the model is half a cell there.
    told = told - told.mean(0) + SIZE / STRIDE / SPEED / 2
    torch.manual_seed(0)
    new = Learner(world.shape, world.draws).to(data.device)  # What it has learned from frames alone is no good start.
    world.things, world.act = new.things, new.act
    world.requires_grad_(False)
    learns = [weight for part in (world.things, world.act) for weight in part.requires_grad_(True).parameters()]
    best = torch.optim.AdamW(learns, rate, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, steps, pct_start=0.05, cycle_momentum=False)
    for _ in range(steps):
        some = torch.randint(len(states), (512,), generator=rng).to(data.device)
        off = world.place(states[some].float()) - told[some]
        best.zero_grad(set_to_none=True)
        F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.2).backward()  # Not all that it imagines is right.
        best.step()
        plan.step()
    middle, most = torch.quantile(off.norm(dim=1).cpu() / STRIDE, torch.tensor([0.5, 0.9])).tolist()
    print(f"  its sense of place: {middle:.2f} cells off in the middle, 90% within {most:.2f}", flush=True)
    world.requires_grad_(True)


@torch.no_grad()
def find_compass(world: World, data: Frames, number: int = 4000) -> Tensor:
    """(3, 2) how to turn `World.place` into a place on the map. From one frame to the next, a map changes most where
    the agent is. So this fits the one to the other, on frames of the play. No true position is needed."""
    images, _, _ = data.windows(number, torch.Generator().manual_seed(8), looks=(0, 1))
    states = in_parts(world.encode, images.flatten(0, 1))
    before, after = states.unflatten(0, (number, 2)).unbind(1)
    change = (after - before).square().mean(1).flatten(1)  # (N, 64)
    moved = change.sum(1) > change.sum(1).median() / 10  # Not where a wall has held the agent.
    share = change[moved].square()
    middle = share @ places(data.device).flatten(0, 1) / share.sum(1, keepdim=True)
    place = in_parts(world.place, states).unflatten(0, (number, 2)).mean(1)[moved]
    told = torch.column_stack([place, torch.ones(len(place), device=data.device)]).cpu().double()
    return torch.linalg.lstsq(told, middle.cpu().double()).solution.float().to(data.device)


def export(world: Learner, data: Frames, path: Path, name: str) -> None:
    """Write a checkpoint for the search: the model without what it needs only to learn, its compass, and how much a
    place far from the agent has to change to count: a quarter of what is usual in the rare steps of the play."""
    compass = find_compass(world, data)
    mind, (episode, frame, turn) = Mind(world, compass, 0.0), rare_turned(data, rare_steps(data))
    before, after = (data.encoded(world, episode, frame + ahead, turn) for ahead in (0, STRIDE))
    with torch.no_grad():
        enough = 0.25 * mind.far_change(after - before, after)[0].median().item()
    plain = World(world.shape)
    plain.load_state_dict({k: v for k, v in world.state_dict().items() if not k.startswith(("probe.", "paint."))})
    W.save(str(path), plain, compass, enough, model=name, learned_from="the play of play.py, 400k steps")


def keep(world: Learner, path: Path) -> None:
    torch.save({"shape": asdict(world.shape), "draws": world.draws, "weights": world.state_dict()}, path)


def load(path: Path, device: torch.device) -> Learner:
    kept = torch.load(path, map_location=device, weights_only=True)
    world = Learner(Shape(**kept["shape"]), kept["draws"]).to(device)
    world.load_state_dict(kept["weights"])
    return world


def learn(name: str, out: Path, data: Frames, unseen: Frames, seed: int) -> Learner:
    """Train one of the three models, from what the one before it has learned."""
    if name == "A":
        torch.manual_seed(seed)
        world = Learner(Shape()).to(data.device)
        train(world, data, unseen, STEPS[name], 1e-3, seed)
    elif name == "A-draws":
        start = load(out / "A.pt", data.device)
        torch.manual_seed(seed)
        world = grown(start, Shape(), draws=True).to(data.device)
        train(world, data, unseen, STEPS[name], 4e-4, seed)
    else:
        torch.manual_seed(seed)
        world = grown(load(out / "A-draws.pt", data.device), Shape(across=32), draws=True).to(data.device)
        train_second(world, data, unseen, STEPS[name], seed)
    return world


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the folder for the models")
    parser.add_argument("--seed", type=int, default=0)
    gpu = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    parser.add_argument("--device", default=gpu)
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(given.device)
    data, unseen = (Frames(generate(**play)["arrays"], device) for play in ({}, UNSEEN))
    for name in STEPS:
        kept, path, began = given.out / f"{name}.pt", given.out / f"{name}.npz", time.time()
        if path.exists():
            continue
        print(f"{name}, seed {given.seed}", flush=True)
        if not kept.exists():
            keep(learn(name, given.out, data, unseen, given.seed), kept)
        world = load(kept, device)
        keep_track(world, data)
        export(world, data, path, name)
        print(f"  finished after {(time.time() - began) / 60:.0f} minutes: {path}", flush=True)


if __name__ == "__main__":
    main()
