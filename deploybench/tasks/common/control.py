"""Quaternion and tool-frame helpers shared by the scripted experts and the process classes.

Quaternions are ``(w, x, y, z)``. Every function here is the single copy of what each task package
used to carry on its own; the arithmetic is unchanged, so every task's actions stay bit-identical.
Pure numpy: no simulator import.
"""

from __future__ import annotations

import math

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    """``v`` scaled to length 1."""
    return v / np.linalg.norm(v)


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return unit(np.array([w, x, y, z]))


def slerp_step(q: np.ndarray, goal: np.ndarray, max_angle: float) -> np.ndarray:
    """``q`` turned towards ``goal`` by at most ``max_angle`` radians along the short arc."""
    d = float(np.dot(q, goal))
    if d < 0:
        goal, d = -goal, -d
    angle = 2.0 * math.acos(min(1.0, d))
    if angle <= max_angle:
        return goal.copy()
    half = angle / 2
    u = max_angle / angle
    return unit((math.sin((1 - u) * half) * q + math.sin(u * half) * goal) / math.sin(half))


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of a quaternion."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b``."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation of ``angle`` radians about the unit vector ``axis``."""
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)])


def yaw_quat(yaw: float) -> np.ndarray:
    """Rotation of ``yaw`` radians about +z."""
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def heading_frame(yaw: float, pitch: float, flip: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(quat, approach axis, closing axis)`` of a tool heading ``yaw`` and ``pitch`` below horizontal (radians).

    The closing axis is horizontal; ``flip`` rolls the tool half a turn about its approach axis.
    """
    c, s = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    sign = -1.0 if flip else 1.0
    y = (sy * sign, -cy * sign, 0.0 * sign)
    z = (cy * c, sy * c, -s)
    # Explicit 3-vector cross keeps the original floating-point order while
    # avoiding the axis normalization and broadcasting of np.cross/stack.
    x = (y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0])
    return mat_to_quat(np.array([x, y, z]).T), np.array(z), np.array(y)


def tool_quat(yaw: float, pitch: float, flip: bool = False) -> np.ndarray:
    """Tool orientation heading ``yaw`` and ``pitch`` below horizontal (radians), closing axis horizontal."""
    return heading_frame(yaw, pitch, flip)[0]
