"""How ``sim.watch`` shows CamshaftTending-v0: the whole cell from the conveyor side, a scoreboard of the line.

MuJoCo's passive viewer without camera insets (any robot card); the viewer camera looks across the conveyor at the
robot and both racks, as the source clip does.
"""

from __future__ import annotations

from deploybench.tasks.common.envspec import ViewSpec


def _on_event(event: dict, tally: dict[str, int]) -> str | None:
    if event["type"] == "slot":
        tally[event["result"]] += 1
        return f"t={event['t']:6.1f}s  pocket {event['result']}" if event["result"] != "loaded" else None
    if event["type"] in ("spilled", "dropped"):
        tally[event["type"]] += 1
        return f"t={event['t']:6.1f}s  camshaft {event['type']}"
    return None


VIEW = ViewSpec(
    env_module="deploybench.tasks.camshaft.env",
    expert="deploybench.tasks.camshaft.expert:ScriptedExpert",
    lookat=(0.45, 0.0, 0.11),
    distance=2.15,
    azimuth=-90.0,
    elevation=-42.0,
    tally=("loaded", "missed", "misseated", "spilled", "dropped"),
    on_event=_on_event,
    reference_robot_only=False,
)
