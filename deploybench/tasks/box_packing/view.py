"""How ``sim.watch`` shows BoxPacking-v0: wrists and a zoomed top view, a scoreboard of boxes and cartons."""

from __future__ import annotations

from deploybench.tasks.common.envspec import ViewSpec


def _on_event(event: dict, tally: dict[str, int]) -> str | None:
    kind = event["type"]
    if kind == "packed":
        tally["packed"] += 1
        return f"t={event['t']:6.1f}s  packed (layer {event['layer']})"
    if kind == "unpacked":
        tally["packed"] -= 1
    elif kind == "carton_complete":
        tally["cartons"] += 1
        return f"t={event['t']:6.1f}s  carton complete ({event['n']} boxes)"
    elif kind == "rework":
        tally["rework"] += 1
    return None


VIEW = ViewSpec(
    env_module="deploybench.tasks.box_packing.env",
    expert="deploybench.tasks.box_packing.expert:make_expert",
    cameras=(
        ("robot/left/wrist_cam", "left wrist"),
        ("top", "top (context)"),
        ("robot/right/wrist_cam", "right wrist"),
    ),
    lookat=(0.55, 0.0, 0.05),
    distance=1.9,
    azimuth=200.0,
    elevation=-35.0,
    zoom={"top": (140 / 960, 40 / 540, 820 / 960, 500 / 540)},  # onto the carton and the supplies
    tally=("packed", "cartons", "rework"),
    on_event=_on_event,
)
