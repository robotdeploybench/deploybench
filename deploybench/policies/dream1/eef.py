"""Dream-1 base-model EEF wire format, using the simulated arm bases and native IK."""

import numpy as np
from dream_ik.decode import mat_to_rot6d, rot6d_to_mat
from scipy.spatial.transform import Rotation

from deploybench.core.observations import YAM_CAMERAS
from deploybench.tasks.common.control import quat_matrix

# Columns of the Dream TCP expressed in DeployBench TCP coordinates.
# X follows the jaws (+Y), Z points toward the fingertips (+Z).
DREAM_IN_TCP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SIDES = ("left", "right")


def _spans(parts):
    spans = {}
    offset = 0
    for side in SIDES:
        for field, width in parts.items():
            spans[f"{side}_{field}"] = [offset, offset + width]
            offset += width
    return spans


POSE = {"eef_xyz": 3, "eef_rot6": 6, "grip": 1}
EEF = {
    "state": _spans({"arm": 6, "gripper": 1, **POSE}),
    "action": _spans(POSE),
    "video": {role: f"observation.images.{role}" for role in YAM_CAMERAS},
}


class ToolFrames:
    """Static per-arm base transforms. The serving frame is each fixed physical base."""

    def __init__(self, env):
        model = env.ik.model
        bases = []
        for arm in env.embodiment.arms:
            first = model.joint(arm.joints[0]).bodyid[0]
            base = model.body(model.body_parentid[first])
            bases.append(env.embodiment.prefix + base.name)
        self.origins, quats = env.sim.body_poses(bases)
        self.rotations = np.stack([quat_matrix(q) for q in quats])

    def observe(self, obs, openings):
        state = {}
        for i, side in enumerate(SIDES):
            base_from_world = self.rotations[i].T
            xyz = base_from_world @ (obs["tcp_pos"][i] - self.origins[i])
            rotation = base_from_world @ quat_matrix(obs["tcp_quat"][i]) @ DREAM_IN_TCP
            key = f"state.{side}_"
            state[key + "arm"] = [0.0] * 6  # YAM slots required by the base checkpoint
            state[key + "gripper"] = state[key + "grip"] = [float(openings[i])]
            state[key + "eef_xyz"] = xyz.tolist()
            state[key + "eef_rot6"] = mat_to_rot6d(rotation).tolist()
        return state

    def unpack(self, reply):
        parts = reply["per_key"]
        arms = []
        for i, side in enumerate(SIDES):
            key = f"action.{side}_"
            xyz, rot, grip = (np.asarray(parts[key + field], dtype=float) for field in POSE)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
                raise ValueError("expected nonempty EEF positions (steps, 3)")
            n = len(xyz)
            if rot.shape != (n, 6) or grip.shape not in ((n,), (n, 1)):
                raise ValueError("invalid Dream-1 rotation or grip chunk")
            if not all(np.isfinite(a).all() for a in (xyz, rot, grip)):
                raise ValueError("non-finite Dream-1 target")
            if np.any(np.linalg.norm(np.cross(rot[:, :3], rot[:, 3:]), axis=1) < 1e-8):
                raise ValueError("degenerate Dream-1 rotation")
            world = xyz @ self.rotations[i].T + self.origins[i]
            matrices = self.rotations[i] @ rot6d_to_mat(rot) @ DREAM_IN_TCP.T
            quat = Rotation.from_matrix(matrices).as_quat()[:, [3, 0, 1, 2]]
            arms.append(np.column_stack((world, quat, 1 - 2 * grip.clip(0, 1))))
        return np.hstack(arms)
