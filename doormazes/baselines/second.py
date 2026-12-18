"""How B learns its second predictor, which looks at the map as a whole. `train.py` runs it.

The first predictor looks at every place and its neighbours. So it can't know that a door far away opens when the agent
comes to its button. The second one adds what it misses (see `world.Across`). All else in the model stays as it is.

A button is pressed in one of a thousand steps of the play, and the door is a small part of what changes then. In the
training of the model as a whole, it would be lost. So this practises the thousandth of the steps in which the image
changes most, which is known from the frames alone. In each, two things are measured on scales of their own: what
changes around the place that changes most, and what changes elsewhere. Next to that, ordinary windows teach it to keep
quiet.

The search mostly asks what happens after steps that the model has imagined itself. So the model imagines its way to
the rare steps as well, up to `LEAD` steps of its own. With practice on frames alone, it foresaw doors only in a step
from a frame. And half of the practice are the steps just before and after the rare ones. Without them, it imagined
that a button is pressed as soon as the agent was near it.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from .frames import Frames
from .learner import LOOKS, Learner, describe, losses
from .search import places
from .world import STRIDE, World, in_parts

LEAD = 16  # The most steps of the model that it imagines before a rare step.


@torch.no_grad()
def rare_steps(data: Frames, share: float = 0.001) -> Tensor:
    """(K, 2) the episodes, and the frames before, of the steps in which the image changes most: this `share` of all
    steps. Nearly all others only move the agent."""
    episodes, frames = data.positions.shape[:2]
    at = torch.cartesian_prod(*(torch.arange(n, device=data.device) for n in (episodes, frames - 1)))

    def changed(episode: Tensor, frame: Tensor) -> Tensor:
        before, after = (data.draw(episode, frame + step, torch.zeros_like(episode)) for step in (0, 1))
        change = (after - before).abs().amax(1).sum((1, 2))
        return change.cpu()  # Waits for each part. Otherwise a Mac's GPU holds all of them at once: over 20 GB.

    change = in_parts(changed, *at.unbind(1)).to(data.device)
    return at[change.topk(round(share * len(at))).indices]


def rare_turned(data: Frames, steps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(N,) the episode, the frame before and the turn of the steps of the model that have one of some (K, 2) steps from
    `rare_steps`, in all 8 turns. There are two of each, because a step of the model takes two of the world."""
    last = data.positions.shape[1] - 1 - STRIDE
    early = [torch.stack([steps[:, 0], (steps[:, 1] - back).clamp(0, last)], 1) for back in range(STRIDE)]
    episode, frame = torch.cat(early).repeat(8, 1).unbind(1)
    return episode, frame, torch.arange(8, device=data.device).repeat_interleave(len(episode) // 8)


def steps_to_practise(data: Frames, rng: torch.Generator) -> tuple[tuple[Tensor, ...], int]:
    """The steps of the model to practise: the episode, the frame before and the turn of each, and how many steps the
    model imagines before it. First come all rare ones with every lead, and their number is the second result. The rest
    are up to 5 steps before or 2 after a rare one."""
    rare, last = rare_turned(data, rare_steps(data)), data.positions.shape[1] - 1 - STRIDE
    every = [x.repeat(LEAD + 1) for x in rare]
    lead = torch.arange(LEAD + 1, device=data.device).repeat_interleave(len(rare[0]))
    episode, frame, turn = (x.repeat(8) for x in rare)
    shift, some = (torch.randint(n, (len(frame),), generator=rng).to(data.device) for n in (7, LEAD + 1))
    shifts = torch.tensor([-5, -4, -3, -2, -1, 1, 2], device=data.device)
    frame = (frame + STRIDE * shifts[shift]).clamp(0, last)
    both = zip([*every, lead], (episode, frame, turn, some))
    return tuple(torch.cat(pair) for pair in both), len(lead)


@torch.no_grad()
def led(world: World, data: Frames, at: tuple[Tensor, ...], lead: Tensor) -> Tensor:
    """(N, C, 8, 8) the latent states before some steps, once the model has imagined its way there.

    Args:
        at: (N,) the episode, the frame and the turn of each.
        lead: (N,) how many steps of the model it imagines before that. Fewer if the episode begins too late.
    """
    episode, frame, turn = at
    lead = torch.minimum(lead, frame // STRIDE)
    states = data.encoded(world, episode, frame - lead * STRIDE, turn)
    for left in range(int(lead.max()), 0, -1):
        going = lead >= left
        actions = data.moves(episode[going], (frame - left * STRIDE)[going], turn[going])
        states[going] = world.predict(states[going], actions)
    return states


def far_off(positions: Tensor, reach: float = 2.5) -> Tensor:
    """(N, 2) places on the map -> (N, 8, 8) bool, the places that are out of reach of them. What the agent does changes
    a map only around itself, except if it opens a door."""
    return (places(positions.device) - positions[:, None, None]).abs().amax(-1) >= reach


def missed(guess: Tensor, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor]:
    """What a prediction misses of the change from some latent states to others, as a share of that change: around the
    place that changes most in each, and elsewhere."""
    change, off = ((after - x).square().mean(1) for x in (before, guess))  # (N, 8, 8)
    most = places(change.device).flatten(0, 1)[change.flatten(1).argmax(1)]
    elsewhere = far_off(most)
    return tuple((off * some).sum() / (change * some).sum() for some in (~elsewhere, elsewhere))


def train_second(
    world: Learner,
    data: Frames,
    unseen: Frames,
    steps: int,
    seed: int,
    number: int = 1024,
    batch: int = 32,
    rate: float = 1e-3,
) -> None:
    """Train the second predictor of a model, and nothing else, on `number` steps from `steps_to_practise`, half of them
    rare ones, and `batch` ordinary windows at a time."""
    began = time.time()
    world.requires_grad_(False)
    learns = list(world.second.requires_grad_(True).parameters())
    rng, best = torch.Generator().manual_seed(seed), torch.optim.AdamW(learns, rate, weight_decay=1e-4)
    at, count = steps_to_practise(data, rng)
    # Until a rare step, the second predictor has nothing to say. So the first one imagines all the ways there, once.
    begins = in_parts(lambda *some: led(world, data, some[:3], some[3]).half(), *at)
    print(f"{sum(x.numel() for x in learns):,} parameters, {count:,} ways to rare steps", flush=True)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, steps, pct_start=0.05, cycle_momentum=False)
    every, sums = max(1, steps // 10), torch.zeros(3, device=data.device)
    halves = (0, count), (count, len(begins))
    for step in range(1, steps + 1):
        some = [torch.randint(low, high, (number // 2,), generator=rng) for low, high in halves]
        some = torch.cat(some).to(data.device)
        episode, frame, turn, _ = (x[some] for x in at)
        images, *rest = data.windows(batch, rng, LOOKS)
        with torch.no_grad():
            states = world.encode(images.flatten(0, 1)).unflatten(0, images.shape[:2])
            before, after = (data.encoded(world, episode, frame + ahead, turn) for ahead in (0, STRIDE))
        guess = world.predict(begins[some].float(), data.moves(episode, frame, turn))
        terms = torch.stack([losses(world, states, *rest)["missed"], *missed(guess, before, after)])
        best.zero_grad(set_to_none=True)
        terms.sum().backward()
        if torch.nn.utils.clip_grad_norm_(learns, 1.0).isfinite():
            best.step()
        plan.step()
        sums += terms.detach()
        if step % every == 0:
            usual, around, elsewhere = (sums / every).tolist()
            took = f"{step} ({time.time() - began:.0f} s)"
            print(
                f"{took}: missed {usual:.3f}, around rare changes {around:.3f}, elsewhere {elsewhere:.3f}", flush=True
            )
            print(f"  unseen mazes: {describe(world, unseen)}", flush=True)
            foreseen, alarms = foresight(world, unseen)
            print(f"  doors foreseen there: {foreseen:.0%}, false alarms: {alarms:.1%}", flush=True)
            sums.zero_()
    world.requires_grad_(True)


@torch.no_grad()
def foresight(world: World, data: Frames) -> tuple[float, float]:
    """Of the doors that open in some play, the share of which the model foresees more than half of what changes far
    from the agent, in the step in which it comes to the button. And the share of as many random other steps in which it
    imagines at least a quarter of a door to change there."""
    last = data.scenes.shape[1] - STRIDE
    pressed = data.scenes[:, STRIDE:] != data.scenes[:, :last]
    rng, parts, (episodes, at) = torch.Generator().manual_seed(6), [], pressed.nonzero(as_tuple=True)
    other = torch.randint(pressed.numel(), (len(at),), generator=rng).to(data.device)
    for episode, frame in (episodes, at), (other // last, other % last):
        turn = torch.randint(8, (len(episode),), generator=rng).to(data.device)
        before, after = (data.encoded(world, episode, frame + steps, turn) for steps in (0, STRIDE))
        there = far_off(data.where(episode, frame + STRIDE, turn))[:, None]
        guess = (in_parts(world.predict, before, data.moves(episode, frame, turn)) - before) * there
        true = (after - before) * there
        parts.append([x.flatten(1).square().sum(1) for x in (true, guess, guess - true)])
    (door, _, off), (_, random, _) = parts
    return (off / door < 0.5).float().mean().item(), (random / door.median() > 0.25).float().mean().item()
