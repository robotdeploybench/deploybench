"""How ``sim.watch`` shows ScrewSorting-v0: the head camera and both wrists, a scoreboard of sorted parts."""

from __future__ import annotations

from deploybench.tasks.common.envspec import ViewSpec


def _on_event(event: dict, tally: dict[str, int]) -> str | None:
    if event["type"] == "sorted":
        tally["correct"] += event["result"] == "correct"
        tally["wrong"] += event["result"] == "wrong"
        return f"t={event['t']:6.1f}s  sorted {event['result']} (type {event['kind']})"
    if event["type"] == "batch_done":
        return f"t={event['t']:6.1f}s  batch done"
    if event["type"] == "dropped":
        tally["dropped"] += 1
    return None


VIEW = ViewSpec(
    env_module="deploybench.tasks.screw_sorting.env",
    expert="deploybench.tasks.screw_sorting.expert:make_expert",
    cameras=(("robot/left/wrist_cam", "left wrist"), ("head", "head camera"), ("robot/right/wrist_cam", "right wrist")),
    lookat=(0.55, 0.0, 0.05),
    distance=1.5,
    azimuth=-35.0,
    elevation=-30.0,
    tally=("correct", "wrong", "dropped"),
    on_event=_on_event,
)
