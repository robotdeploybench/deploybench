"""System and task prompts for the OpenRouter DeployBench controller."""

from __future__ import annotations

from deploybench.core.registry import spec

FIXED_HISTORY_TURNS = 2

CONTROL_NOTES = """You control a robot in a DeployBench simulation at 20 Hz.
Each reply must call exactly one tool.

Action rules:
- Use absolute world-frame TCP targets (metres) and a normalized quaternion (w, x, y, z).
- Gripper: -1 is open, +1 is closed. Intermediate values set opening.
- Prefer small moves from the current tcp_pos / tcp_quat rather than large jumps.
- Do not invent sensors. Use the observation JSON and any attached synchronized RGB views (overhead, wrist_l = left, wrist_r = right).
- Judging and success are handled by the simulator; keep commanding until the session ends.
"""


def system_prompt(*, n_arms: int, chunk_steps: int, fixed: bool = False) -> str:
    arms = (
        "one arm"
        if n_arms == 1
        else f"{n_arms} arms (index with the arm argument; unused arms keep their last command)"
    )
    if fixed:
        return f"{CONTROL_NOTES}This mount has {arms}. Each command lasts exactly {chunk_steps} ticks ({chunk_steps / 20:g} s). Return only the tool call."
    return (
        f"{CONTROL_NOTES}\n"
        f"This mount has {arms}. Default hold_steps is {chunk_steps} "
        f"({chunk_steps / 20.0:.2f} s at 20 Hz) if you omit it."
    )


def task_brief(task_id: str) -> str:
    task = spec(task_id)
    return f"Task: {task.id}\nGoal: {task.description}"


def observation_message(task_id: str, sensors: dict, *, step: int, compact: bool = False) -> str:
    import json

    from deploybench.agents.serialize import jsonable

    body = {
        "task_id": task_id,
        "control_step": step,
        "observation": jsonable(sensors),
    }
    if compact:
        return json.dumps({"step": step, "observation": body["observation"]}, separators=(",", ":"))
    return (
        "Current non-privileged proprioception follows. "
        "Call set_pose or hold for the next motion chunk.\n"
        f"```json\n{json.dumps(body, indent=2)}\n```"
    )
