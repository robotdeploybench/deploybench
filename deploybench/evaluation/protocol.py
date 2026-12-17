"""Finite YAM orders. Only the judge sees the task process and determines when to stop."""

import math

import numpy as np


def progress_timeout(rules, task):
    """Use the same window for instructions, simulation and action replay."""
    if "no_progress_s_by_task" in rules:
        return rules["no_progress_s_by_task"][task]
    return rules.get("no_progress_s")


def fold_progress(milestones, retained):
    """Secondary percentage only. Four walls, two inner flaps and four corners."""
    points = {"pickup": 10, "seat": 15, "wall": 6.25, "tuck": 10, "corner": 2.5, "extract": 10}
    return 100.0 if retained else sum(points[key.split("/")[0]] for key in set(milestones))


class OrderMonitor:
    """Observe the post-step state. Machine waits pause inactivity, never the deadline."""

    def __init__(self, task, rules, seconds):
        self.task = task
        self.rules = rules
        self.limit = round(20 * seconds)
        window = progress_timeout(rules, task)
        self.progress_limit = None if window is None else round(20 * window)
        self.steps = self.idle = self.wait = self.units = 0
        self.best = self.since_best = 0
        self.anchor = None
        self.reason = None
        self.changes = []
        self.milestones = None

    def __call__(self, env, obs):
        from .orders import progress

        if self.task == "BoxFolding-v0" and self.rules.get("fold_progress"):
            self.milestones = env.process.milestones
        return self.advance(progress(self.task, env), obs)

    def advance(self, state, obs):
        self.steps += 1
        pos, quat = obs["tcp_pos"], obs["tcp_quat"]
        if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
            raise ValueError("invalid tool pose")
        if self.anchor is None:
            self.anchor = pos.copy(), quat.copy()
        start, orientation = self.anchor
        moved = np.any(np.linalg.norm(pos - start, axis=1) >= self.rules["motion_m"])
        rotated = np.any(abs((quat * orientation).sum(axis=1)) <= math.cos(self.rules["rotation_rad"] / 2))
        milestone = state.locks if self.task == "BoxFolding-v0" else state.units
        improved = milestone > self.best
        if moved or rotated or state.units > self.units or improved:
            self.idle = 0
            self.anchor = pos.copy(), quat.copy()
        elif not state.waiting:
            self.idle += 1
        # Tool motion and regaining revoked credit do not restart the progress window.
        if improved:
            self.best, self.since_best = milestone, 0
        elif not state.waiting:
            self.since_best += 1
        self.wait += int(state.waiting)
        if self.units != state.units:
            self.changes.append([self.steps, int(state.units)])
        self.units = int(state.units)
        if state.complete:
            self.reason = "complete"
        elif state.irreversible:
            self.reason = "irreversible"
        elif self.steps >= self.limit:
            self.reason = "deadline"
        elif self.idle >= 20 * self.rules["stall_s"]:
            self.reason = "stall"
        elif self.progress_limit is not None and self.since_best >= self.progress_limit:
            self.reason = "no_progress"
        return self.reason is not None

    def result(self):
        if self.reason is None:
            raise ValueError("order ended without a valid stop")
        result = dict(units=self.units, stop=self.reason, wait_s=self.wait / 20, changes=self.changes)
        if self.milestones is not None:
            result["fold_milestones"] = self.milestones
            result["task_progress"] = fold_progress(self.milestones, self.units)
        return result


def outcome(condition, end):
    """Charge the full deadline on a failed order, even for an early stop."""
    order = end["controller_stats"]["order"]
    target, units = condition["target"], order["units"]
    reason = order["stop"]
    elapsed = end["steps"] / 20
    limit = condition["seconds"]
    success = reason == "complete"
    if (
        type(units) is not int
        or not 0 <= units <= target
        or reason not in ("complete", "stall", "irreversible", "deadline", "no_progress")
        or (success and units != target)
        or not 0 < elapsed <= limit
        or (reason == "deadline" and elapsed != limit)
        or not 0 <= order["wait_s"] <= elapsed
        or not math.isclose(end["sim_s"], elapsed, abs_tol=1e-8)
    ):
        raise ValueError("invalid order result")
    charged = elapsed if success else limit
    return dict(
        **({"task_progress": order["task_progress"]} if "task_progress" in order else {}),
        target=target,
        useful=units,
        success=success,
        completion_rate=100 * units / target,
        stop_reason=reason,
        actual_s=elapsed,
        charged_s=charged,
        machine_wait_s=order["wait_s"],
        completion_s=elapsed if success else None,
        session_units_per_min=60 * units / charged,
    )
