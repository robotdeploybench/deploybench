"""Seeded demonstration decisions and frame-aligned annotations, outside policy inputs."""

from __future__ import annotations

import numpy as np


class DemoEpisode:
    """One controller per reset. Sampling a pause never advances the grasp or error stream."""

    def __init__(self, seed, fps, *, mistake_probability=0.1, pause_probability=0.4):
        if not (0 <= mistake_probability <= 1 and 0 <= pause_probability <= 1):
            raise ValueError("Demonstration probabilities must be between 0 and 1")
        self.fps = fps
        self.frame = 0
        self.notes = []
        self.segments = []
        self._correcting = False
        self._next_note = 0
        self.mistake_probability = mistake_probability
        self.pause_probability = pause_probability
        streams = np.random.SeedSequence(seed).spawn(3)
        self.rng, self._pauses, errors = map(np.random.default_rng, streams)
        self._pending_mistake = bool(errors.random() < mistake_probability)

    def mistake(self):
        """Allow one correction at the first eligible opportunity in a sampled episode."""
        pending, self._pending_mistake = self._pending_mistake, False
        return pending

    def pause_steps(self):
        """Sample a brief dwell in physical time, rounded to complete control frames."""
        if self._pauses.random() >= self.pause_probability:
            return 0
        return max(1, round(self._pauses.uniform(0.08, 0.24) * self.fps))

    def note(self, kind, **fields):
        self.notes.append(dict(frame=self.frame, kind=kind, **fields))

    def observe(self, expert, reward, events, event_start):
        """Close a segment at a change of phase, arm target or executed decision."""
        state = getattr(expert, "state", None) or "idle"
        annotate = getattr(expert, "annotate", None) or getattr(expert, "demo_target", None)
        target = annotate() if annotate else {}
        for note in self.notes[self._next_note :]:
            if note["kind"] == "mistake":
                self._correcting = True
            elif note["kind"] == "recovery":
                self._correcting = False
        if (
            not self.segments
            or self._next_note != len(self.notes)
            or self.segments[-1]["subtask_name"] != state
            or self.segments[-1]["target"] != target
        ):
            self.segments.append(
                dict(
                    start=self.frame,
                    subtask_name=state,
                    target=target,
                    is_mistake=self._correcting,
                    subtask_return=0.0,
                    subtask_success=None,
                    event_start=event_start,
                )
            )
        self._next_note = len(self.notes)
        segment = self.segments[-1]
        segment["end"] = self.frame + 1
        segment["event_end"] = event_start + len(events)
        segment["subtask_return"] += float(reward)
        for event in events:
            verdict = _verdict(event, target)
            if verdict is not None:
                segment["subtask_success"] = verdict and segment["subtask_success"] is not False

    def metadata(self):
        return dict(
            version=1,
            mistake_probability=self.mistake_probability,
            pause_probability=self.pause_probability,
            decisions=self.notes,
            segments=self.segments,
        )


def _verdict(event, target):
    """Only explicit simulator judgments count. Unjudged intermediate states stay null."""
    kind = event["type"]
    # A pocket may be empty or carry an earlier part while the arms work on the next.
    if kind == "hole" and event.get("hole") not in target.get("arm_hole", ()):
        return None
    if kind == "slot" and event.get("carrier") not in target.get("arm_slat", ()):
        return None
    for key in ("art", "screw", "part"):
        if key in event and event[key] >= 0 and event[key] not in target.get("arm_target", ()):
            return None
    if kind in ("slot", "hole"):
        return event["result"] == "loaded"
    if kind == "sorted":
        return event["result"] == "correct"
    if kind == "blank_removed":
        return event["result"] in ("closed", "folded")
    if kind in ("dropped", "spilled", "unpacked", "fold_lost", "rework"):
        return False
    if kind in ("packed", "carton_complete", "tucked", "locked"):
        return True
    return None


def verify_annotations(record, summary):
    """Check boundaries and error labels against the decisions executed at each frame."""
    if "ocbench_version" not in summary and "ocbench" not in record:
        return  # Pre-annotation exports and unmodified controllers.
    data = record.get("ocbench", {})
    if summary["mode"] != "ocbench" or data.get("version") != 1 or summary.get("ocbench_version") != 1:
        raise ValueError("Missing or incompatible OCBench annotations")
    for field in ("mistake_probability", "pause_probability"):
        if not 0 <= data[field] <= 1 or data[field] != summary[field]:
            raise ValueError(f"Invalid {field}")
    frame = index = 0
    correcting = False
    notes = data["decisions"]
    events = record["events"]
    event_index = data["segments"][0]["event_start"] if data["segments"] else 0
    for segment in data["segments"]:
        if not (segment["start"] == frame < segment["end"] <= record["frames"]):
            raise ValueError("Invalid subtask frame range")
        if not (0 <= event_index == segment["event_start"] <= segment["event_end"] <= len(events)):
            raise ValueError("Invalid subtask event range")
        while index < len(notes) and notes[index]["frame"] == frame:
            kind = notes[index]["kind"]
            if kind in ("mistake", "recovery"):
                if correcting == (kind == "mistake"):
                    raise ValueError("Invalid mistake/recovery sequence")
                correcting = kind == "mistake"
            if kind == "pause" and notes[index]["steps"] <= 0:
                raise ValueError("Invalid pause length")
            index += 1
        if segment["is_mistake"] != correcting or not np.isfinite(segment["subtask_return"]):
            raise ValueError("Invalid subtask annotations")
        verdicts = [_verdict(e, segment["target"]) for e in events[event_index : segment["event_end"]]]
        judged = [v for v in verdicts if v is not None]
        if segment["subtask_success"] != (all(judged) if judged else None):
            raise ValueError("Incorrect subtask outcome")
        frame, event_index = segment["end"], segment["event_end"]
    if frame != record["frames"] or index != len(notes) or event_index != len(events):
        raise ValueError("Incomplete OCBench annotations")
