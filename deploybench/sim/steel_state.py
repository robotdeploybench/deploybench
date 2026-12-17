"""Free-joint conversion for the MuJoCo mirror, independent of the Steel runtime."""

from __future__ import annotations

import mujoco as mj
import numpy as np


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise 3D cross product without NumPy's general axis handling."""
    x, y, z = a.T
    i, j, k = b.T
    return np.stack((y * k - z * j, z * i - x * k, x * j - y * i), axis=1)


class FreeJointMap:
    """Batch free bodies without assuming consecutive joints or zero COM offsets.

    MuJoCo stores wxyz quaternions, local angular velocity and body-origin
    velocity. Steel stores xyzw, world angular velocity and COM velocity.
    """

    def __init__(self, model: mj.MjModel):
        free = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
        self._bodies = model.jnt_bodyid[free]
        self._wxyz = model.jnt_qposadr[free, None] + [3, 4, 5, 6]
        self._xyzw = self._wxyz[:, [1, 2, 3, 0]]
        self._linear = model.jnt_dofadr[free, None] + [0, 1, 2]
        self._angular = self._linear + 3
        self._matrices = np.empty((len(free), 9))

    def convert(self, q: np.ndarray, v: np.ndarray, body_ipos: np.ndarray, *, to_steel: bool) -> None:
        """Convert in place. The caller owns the buffer and its precision."""
        if not self._bodies.size:
            return
        if not to_steel:
            q[self._xyzw] = q[self._wxyz]

        # Use MuJoCo's exact rotation formula, even for slightly non-unit
        # quaternions. Each call writes one row of the rotation workspace.
        for mat, quat in zip(self._matrices, q[self._wxyz], strict=True):
            mj.mju_quat2Mat(mat, quat)
        rot = self._matrices.reshape(-1, 3, 3)
        offset = (rot @ body_ipos[self._bodies, :, None])[..., 0]
        if to_steel:
            q[self._wxyz] = q[self._xyzw]
            # Round angular velocity to the upload dtype before the cross product.
            v[self._angular] = (rot @ v[self._angular, None])[..., 0]
            v[self._linear] += _cross(v[self._angular], offset)
        else:
            v[self._linear] -= _cross(v[self._angular], offset)
            v[self._angular] = (rot.transpose(0, 2, 1) @ v[self._angular, None])[..., 0]
