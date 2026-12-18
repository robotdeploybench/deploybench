"""Shared headless validation and recording loop."""

from functools import partial

import numpy as np

from deploybench.evaluation.orders import check_stock, progress

from . import SCENARIOS
from .episode import DemoEpisode
from .motion import sample_grasp, transfer_motion

INDEXED_TASKS = {name: demo.event for name, (_, demo) in SCENARIOS.items() if demo.event}
PARKED = {"box_packing": "idle/idle", "screw_sorting": "park|park"}


def rollout(task, env, expert, seed, mode, limit, writer=None, *, mistake_probability=0.1, pause_probability=0.4):
    fps = round(1 / env.control_dt)
    demo = None
    if mode == "ocbench":
        demo = DemoEpisode(seed, fps, mistake_probability=mistake_probability, pause_probability=pause_probability)
        expert.demo = demo
    elif hasattr(expert, "demo"):
        expert.demo = None
    obs, info = env.reset(seed)
    if task == "artichoke":
        check_stock("ArtichokeLoading-v0", env)
        expert.grasp_variant = partial(sample_grasp, np.random.default_rng(seed)) if mode == "ocbench" else None
    expert.reset(env, obs)
    motion = transfer_motion(mode, seed, fps, task, demo=demo)
    events = list(info["events"])
    phases = []
    inactive = 0
    parked = PARKED.get(task) if demo else None
    reason = "horizon" if task in INDEXED_TASKS else "timeout"
    for frame in range(limit):
        if demo:
            demo.frame = frame
        command = expert.act(obs)
        raw = np.asarray(env.hold_action() if command is None else command, dtype=float).copy()
        state = getattr(expert, "state", None)
        if state and (not phases or phases[-1]["state"] != state):
            phases.append({"frame": frame, "state": state})
        action = motion(raw) if motion else raw
        if writer:
            writer.add(frame, obs, raw, action)
        obs, reward, terminated, truncated, info = env.step(action)
        if demo:
            demo.observe(expert, reward, info["events"], len(events))
        events.extend(info["events"])
        if abs(obs["time"] - (frame + 1) * env.control_dt) > env.sim.dt / 2 + 1e-8:
            raise RuntimeError("Control clock drift")
        if task == "artichoke":
            batch = progress("ArtichokeLoading-v0", env)
            if batch.complete or batch.irreversible or (command is None and not batch.waiting):
                reason = "complete" if batch.complete else "incomplete"
                break
        if terminated or truncated or any(e["type"] == "blank_removed" for e in info["events"]):
            reason = "truncated" if truncated else "terminal"
            break
        if parked:
            # Rework and restock take 4 s each, then the carton needs 2 s to settle.
            # Keep the failure, but avoid minutes of parked arms in the training set.
            # Screw retries use an exponential cooldown. A parked arm can still
            # have a scheduled retry (e.g. seed 159), even after 12 quiet seconds.
            retry = task == "screw_sorting" and any(
                until > obs["time"] for until in getattr(expert, "cooldown", {}).values()
            )
            inactive = inactive + 1 if state == parked and not info["events"] and not retry else 0
            if inactive >= 12 * fps:
                reason = "stalled"
                break
    if task in INDEXED_TASKS:
        judged = [e for e in events if e["type"] == INDEXED_TASKS[task]]
        good = sum(e["result"] == "loaded" for e in judged)
        total = len(judged)
    else:
        total = 1
        if task == "screw_sorting":
            counts = env.process.counts
            good = int(terminated and counts["correct"] > 0 and not counts["wrong"] and not counts["dropped"])
        elif task in ("box_folding", "box_folding_jig"):
            good = int(any(e["type"] == "blank_removed" and e["result"] in ("closed", "folded") for e in events))
        else:
            good = int(terminated)
    return dict(
        seed=seed,
        frames=frame + 1,
        seconds=obs["time"],
        end=reason,
        successes=good,
        attempts=total,
        events=events,
        phases=phases,
        **({"ocbench": demo.metadata()} if demo else {}),
        **({"loaded": batch.units, "batch_size": env.cfg.artichoke.pile_init} if task == "artichoke" else {}),
    )
