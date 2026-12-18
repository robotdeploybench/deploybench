"""How ``sim.watch`` shows BoxFolding-v0: the front camera, the two wrists, a scoreboard of folded boxes.

``--level jig`` shows the tool-assisted setup with its own expert."""

from __future__ import annotations

from deploybench.tasks.common.envspec import ViewSpec


def _on_event(event: dict, tally: dict[str, int]) -> str | None:
    kind = event["type"]
    if kind == "folded":
        tally["folded"] += 1
        return f"t={event['t']:6.1f}s  folded (blank {event['n']}, {event['after_s']:.1f} s)"
    if kind == "fold_lost":
        tally["folded"] -= 1
        return f"t={event['t']:6.1f}s  fold lost (blank {event['n']})"
    if kind in ("dropped", "strayed", "timeout"):
        return f"t={event['t']:6.1f}s  failed: {kind}"
    if kind in ("picked", "seated", "extracted"):  # the jig setup's stages
        return f"t={event['t']:6.1f}s  {kind} ({event['after_s']:.1f} s)"
    if kind == "side_up":
        return f"t={event['t']:6.1f}s  wall up: {event['panel']}"
    return None


VIEW = ViewSpec(
    env_module="deploybench.tasks.box_folding.env",
    expert="deploybench.tasks.box_folding.expert:make_expert",
    level_experts={"jig": "deploybench.tasks.box_folding.expert_jig:make_expert"},
    cameras=(
        ("robot/wrist_cam_left", "left wrist"),
        ("cam_front", "front (as in the video)"),
        ("robot/wrist_cam_right", "right wrist"),
    ),
    robot_cameras={
        "i2rt_yam_bimanual": (
            ("robot/left/wrist_cam", "left wrist"),
            ("top", "overhead"),
            ("robot/right/wrist_cam", "right wrist"),
        )
    },
    lookat=(0.0, -0.1, 0.05),
    distance=1.4,
    azimuth=90.0,
    elevation=-30.0,
    tally=("folded",),
    on_event=_on_event,
)
