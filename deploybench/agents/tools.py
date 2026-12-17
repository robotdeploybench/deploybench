"""OpenAI-compatible tool schemas and conversion into DeployBench pose actions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

CONTROL_HZ = 20.0

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_pose",
            "description": (
                "Command absolute world-frame TCP targets. Position is metres; orientation is a "
                "normalized quaternion (w, x, y, z); gripper is -1 (open) to +1 (closed). "
                "For multi-arm mounts, set arm to 0 or 1 (card order). The command is held for "
                "hold_steps control ticks at 20 Hz unless a later call replaces it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "TCP x in metres (world frame)"},
                    "y": {"type": "number", "description": "TCP y in metres (world frame)"},
                    "z": {"type": "number", "description": "TCP z in metres (world frame)"},
                    "qw": {"type": "number", "description": "Orientation w"},
                    "qx": {"type": "number", "description": "Orientation x"},
                    "qy": {"type": "number", "description": "Orientation y"},
                    "qz": {"type": "number", "description": "Orientation z"},
                    "gripper": {
                        "type": "number",
                        "minimum": -1.0,
                        "maximum": 1.0,
                        "description": "Gripper command: -1 open, +1 closed",
                    },
                    "arm": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 1,
                        "description": "Arm index in robot-card order (default 0)",
                    },
                    "hold_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Control ticks to keep this command (default from controller config)",
                    },
                },
                "required": ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hold",
            "description": (
                "Keep the current joint targets without issuing a new pose. Use while waiting for "
                "deployment, settling, or when no motion is needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "hold_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Control ticks to hold (default from controller config)",
                    },
                    "reason": {"type": "string", "description": "Short reason for the event log"},
                },
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class ActionChunk:
    """Buffered low-level commands produced by one tool call."""

    actions: tuple[np.ndarray | None, ...]
    tool: str
    detail: str = ""
    fallback: bool = False


def _normalize_quat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.asarray([qw, qx, qy, qz], dtype=float)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def _arm_block(args: dict[str, Any]) -> np.ndarray:
    gripper = float(np.clip(float(args["gripper"]), -1.0, 1.0))
    quat = _normalize_quat(float(args["qw"]), float(args["qx"]), float(args["qy"]), float(args["qz"]))
    return np.array(
        [float(args["x"]), float(args["y"]), float(args["z"]), *quat.tolist(), gripper],
        dtype=float,
    )


def pose_from_sensors(sensors: dict[str, Any], n_arms: int) -> np.ndarray:
    """Absolute pose action matching the current measured TCP command."""
    tcp_pos = np.asarray(sensors["tcp_pos"], dtype=float).reshape(n_arms, 3)
    tcp_quat = np.asarray(sensors["tcp_quat"], dtype=float).reshape(n_arms, 4)
    gripper = np.asarray(sensors["gripper_cmd"], dtype=float).reshape(n_arms)
    return np.column_stack((tcp_pos, tcp_quat, gripper)).ravel()


def apply_set_pose(
    args: dict[str, Any],
    *,
    n_arms: int,
    baseline: np.ndarray,
    default_hold_steps: int,
) -> ActionChunk:
    """Merge one arm's absolute pose into a full multi-arm action vector."""
    arm = int(args.get("arm", 0))
    if arm < 0 or arm >= n_arms:
        raise ValueError(f"arm {arm} out of range for n_arms={n_arms}")
    steps = int(args.get("hold_steps", default_hold_steps))
    steps = max(1, min(200, steps))
    action = np.asarray(baseline, dtype=float).copy().reshape(n_arms, 8)
    action[arm] = _arm_block(args)
    flat = action.ravel()
    detail = f"arm={arm} steps={steps}"
    return ActionChunk(actions=tuple(flat.copy() for _ in range(steps)), tool="set_pose", detail=detail)


def apply_hold(args: dict[str, Any], *, default_hold_steps: int) -> ActionChunk:
    steps = int(args.get("hold_steps", default_hold_steps))
    steps = max(1, min(200, steps))
    reason = str(args.get("reason", "hold"))
    return ActionChunk(actions=tuple(None for _ in range(steps)), tool="hold", detail=reason)


def fixed_tools():
    from copy import deepcopy

    tools = deepcopy(TOOLS)
    for tool in tools:
        fn = tool["function"]
        fn["parameters"]["properties"].pop("hold_steps")
        fn["description"] = fn["description"].split(" The command is held")[0]
    return tools


def parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw.strip() else {}
    raise TypeError(f"tool arguments must be str or dict, got {type(raw)!r}")


def chunk_from_tool_calls(
    tool_calls: list[dict[str, Any]],
    *,
    n_arms: int,
    baseline: np.ndarray,
    default_hold_steps: int,
    fixed: bool = False,
) -> ActionChunk:
    """Convert the first tool call in a chat completion into an action chunk.

    Extra parallel tool calls are ignored so one decision maps to one chunk.
    """
    reason = "no_tool_call"
    if tool_calls:
        call = tool_calls[0]
        function = call.get("function") or {}
        name = str(function.get("name") or call.get("name") or "")
        reason = f"unknown_tool:{name}"
        try:
            args = parse_tool_arguments(function.get("arguments", call.get("arguments")))
            if not isinstance(args, dict):
                raise ValueError("expected argument object")
            if fixed:
                if name == "set_pose":
                    values = [args[k] for k in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")]
                    if (
                        type(args.get("arm", 0)) is not int
                        or any(type(v) not in (float, int) for v in values)
                        or not np.isfinite(np.asarray(values, dtype=float)).all()
                        or not -1 <= args["gripper"] <= 1
                        or not 1e-8 <= np.linalg.norm(values[3:7]) < np.inf
                    ):
                        raise ValueError("invalid pose")
                args = {**args, "hold_steps": default_hold_steps}
            if name == "set_pose":
                chunk = apply_set_pose(args, n_arms=n_arms, baseline=baseline, default_hold_steps=default_hold_steps)
                if not np.isfinite(chunk.actions[0]).all():
                    raise ValueError("non-finite pose")
                return chunk
            if name == "hold":
                return apply_hold(args, default_hold_steps=default_hold_steps)
        except (KeyError, ValueError, TypeError, OverflowError):
            reason = f"invalid_arguments:{name}"
    return ActionChunk((None,) * default_hold_steps, "hold", reason, fallback=True)


def extract_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Read tool_calls from an OpenAI-style assistant message."""
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        return [call for call in calls if isinstance(call, dict) and isinstance(call.get("function", {}), dict)]
    # Some providers put a single function_call object instead.
    legacy = message.get("function_call")
    if isinstance(legacy, dict):
        return [{"type": "function", "function": legacy}]
    return []
