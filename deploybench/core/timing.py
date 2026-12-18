"""Control timing independent of solver speed. No simulator is shared with a worker."""

from __future__ import annotations

import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from deploybench.core import MODES
from deploybench.policies.interface import Policy


@dataclass(frozen=True)
class Timing:
    mode: str = "paused_world"
    delay_ms: float | None = None
    period_ticks: int = 1
    max_age_ticks: int | None = None
    asynchronous: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("unknown latency mode")
        if self.delay_ms is not None and (
            not math.isfinite(self.delay_ms) or self.delay_ms < 0 or self.mode == "paused_world"
        ):
            raise ValueError("a nonnegative finite delay requires a charged or coupled mode")
        if type(self.period_ticks) is not int or self.period_ticks < 1:
            raise ValueError("period_ticks must be a positive integer")
        if self.max_age_ticks is not None and (type(self.max_age_ticks) is not int or self.max_age_ticks < 0):
            raise ValueError("max_age_ticks must be a nonnegative integer")
        if type(self.asynchronous) is not bool or (
            self.asynchronous and (self.mode != "latency_coupled" or self.delay_ms is not None)
        ):
            raise ValueError("asynchronous inference requires measured latency_coupled mode")


def _timed(f, obs):
    start = time.perf_counter()
    result = f(obs)
    return result, time.perf_counter() - start


class Schedule:
    """One query at a time. A chunk starts on delivery and drains before another query."""

    def __init__(self, ctrl, dt: float, timing: Timing):
        self.ctrl, self.dt, self.cfg = ctrl, dt, timing
        if timing.asynchronous and not isinstance(ctrl, Policy):
            raise ValueError("asynchronous inference requires a detached Policy")
        self.worker = ThreadPoolExecutor(max_workers=1) if timing.asynchronous else None
        self.pending = None
        self.queue = deque()
        self.ready = self.next_query = self.issued = 0
        self.latencies = []
        self.billed = 0.0
        self.stale = self.waiting = self.applied = 0

    def _received(self, chunk, elapsed):
        self.latencies.append(elapsed)
        delay = elapsed if self.cfg.delay_ms is None else self.cfg.delay_ms / 1000.0
        self.ready = self.issued
        if self.cfg.mode == "latency_coupled":
            self.ready += math.ceil(delay / self.dt - 1e-10)
        elif self.cfg.mode == "latency_charged":
            self.billed += delay
        self.queue.extend(chunk)

    def step(self, tick, obs):
        if self.pending is not None and self.pending.done():
            self._received(*self.pending.result())
            self.pending = None
        if not self.queue and self.pending is None and tick >= self.next_query:
            self.issued = tick
            self.next_query = tick + self.cfg.period_ticks
            if isinstance(self.ctrl, Policy):
                # Rendering is sensor acquisition, on the simulation thread, outside inference.
                snapshot = self.ctrl.snapshot(obs)
                if self.worker:
                    self.pending = self.worker.submit(_timed, self.ctrl.infer, snapshot)
                else:
                    self._received(*_timed(self.ctrl.infer, snapshot))
            else:
                action, elapsed = _timed(self.ctrl.act, obs)
                self._received([action], elapsed)
        if self.queue and tick >= self.ready:
            if self.cfg.max_age_ticks is not None and tick - self.issued > self.cfg.max_age_ticks:
                self.stale += len(self.queue)
                self.queue.clear()
            else:
                self.applied += 1
                return self.queue.popleft()
        self.waiting += 1
        return None

    def close(self):
        if self.worker:
            self.worker.shutdown(wait=True)
            if self.pending is not None:
                self._received(*self.pending.result())
                self.pending = None

    def stats(self, sim_s):
        return dict(
            mode=self.cfg.mode,
            queries=len(self.latencies),
            applied=self.applied,
            waiting_ticks=self.waiting,
            stale_actions=self.stale,
            unapplied=len(self.queue),
            inference_s=sum(self.latencies),
            charged_s=self.billed,
            operational_s=sim_s + self.billed,
        )


def validate_clock(schedule: Timing, end: dict) -> None:
    """Recompute charges from the declared delay and measured inference at session close."""
    clock = end["timing"]
    if clock["mode"] != schedule.mode:
        raise ValueError("latency mode differs between manifest and event log")
    for key in ("applied", "waiting_ticks", "queries", "stale_actions", "unapplied"):
        value = clock.get(key, 0) if key in ("stale_actions", "unapplied") else clock[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {key}")
    steps = end["steps"]
    if type(steps) is not int or steps < 1 or clock["waiting_ticks"] + clock["applied"] != steps:
        raise ValueError("inconsistent step counts")
    if not 1 <= clock["queries"] <= (steps - 1) // schedule.period_ticks + 1:
        raise ValueError("inconsistent query count")
    for value in (end["sim_s"], clock["operational_s"], clock["charged_s"], clock.get("inference_s", 0)):
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid duration")
    charge = 0.0
    if schedule.mode == "latency_charged":
        charge = clock["inference_s"] if schedule.delay_ms is None else clock["queries"] * schedule.delay_ms / 1000
    if not math.isclose(clock["charged_s"], charge, abs_tol=1e-9) or not math.isclose(
        clock["operational_s"], end["sim_s"] + charge, abs_tol=1e-9
    ):
        raise ValueError("invalid latency charge")
