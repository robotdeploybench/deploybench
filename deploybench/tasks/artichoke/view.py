"""How ``sim.watch`` shows ArtichokeLoading-v0: wrists and a zoomed top view, a scoreboard of holes."""

from __future__ import annotations

from deploybench.tasks.common.envspec import ViewSpec


def _on_event(event: dict, tally: dict[str, int]) -> str | None:
    if event["type"] != "hole":
        return None
    tally["holes"] += 1
    if event["result"] != "loaded":
        return None
    tally["loaded"] += 1
    tally["upright"] += bool(event["upright"])
    return f"t={event['t']:6.1f}s  loaded{' UPRIGHT' if event['upright'] else ''}"


VIEW = ViewSpec(
    env_module="deploybench.tasks.artichoke.env",
    expert="deploybench.tasks.artichoke.planner:make_expert",
    cameras=(
        ("robot/left/wrist_cam", "left wrist"),
        ("top", "top (context)"),
        ("robot/right/wrist_cam", "right wrist"),
    ),
    lookat=(0.45, 0.0, 0.25),
    distance=2.1,
    azimuth=-35.0,
    elevation=-28.0,
    zoom={"top": (200 / 960, 75 / 540, 760 / 960, 390 / 540)},  # onto the arms and the loading holes
    tally=("holes", "loaded", "upright"),
    on_event=_on_event,
)
