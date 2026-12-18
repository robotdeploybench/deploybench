"""Scaffolding every task's ``metrics.summarize`` follows: the ``session_end`` record, the window, event counts.

``summarize(events)`` of each task is pure (it only reads the event log), so ``deploybench verify`` can re-derive the
summary. What is the same in all of them lives here; what is judged (holes, boxes, parts, slots) stays in the task.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

CLOCK_FIELDS = ("sim_s", "wall_s", "rtf", "controller_latency_ms_mean", "controller_latency_ms_p95")


class SessionLog:
    """An event log seen through its ``session_end`` record and a steady-state start time."""

    def __init__(self, events: list[dict[str, Any]], steady_from_s: float = 0.0) -> None:
        end = next((e for e in reversed(events) if e.get("type") == "session_end"), None)
        if end is None:
            raise ValueError("event log has no session_end record")
        self.events, self.end, self.steady_from_s = events, end, steady_from_s
        self.sim_s = float(end["sim_s"])
        self.window = max(self.sim_s - steady_from_s, 0.0)

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        """Events of ``kind`` at or after the steady-state start."""
        return [e for e in self.events if e.get("type") == kind and e["t"] >= self.steady_from_s]

    def count(self, kind: str) -> int:
        return sum(e.get("type") == kind and e["t"] >= self.steady_from_s for e in self.events)

    def total(self, kind: str, field: str = "n") -> int:
        """Sum of ``field`` over events of ``kind`` (e.g. parts supplied per ``supplied`` event)."""
        return sum(e.get(field, 0) for e in self.of_type(kind))

    def per_hour(self, n: float) -> float | None:
        return 3600.0 * n / self.window if self.window > 0 else None

    def header(self, version: str) -> dict[str, Any]:
        """``metrics_version``, ``window_s`` and ``clocks``: the first keys of every summary."""
        return {
            **({"timing": self.end["timing"]} if "timing" in self.end else {}),
            "metrics_version": version,
            "window_s": [self.steady_from_s, self.sim_s],
            "clocks": {k: self.end.get(k) for k in CLOCK_FIELDS},
        }


Summarizer = Callable[..., dict[str, Any]]
