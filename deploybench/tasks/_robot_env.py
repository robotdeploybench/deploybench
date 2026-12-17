"""Robot control shared by task environments.

- **Action:** a flat array in card order. Each arm takes joint angles (rad), a world TCP
  pose (metres and wxyz quaternion, default), or a world TCP delta (metres and rotation
  vector in radians). Each arm ends with an absolute gripper command (-1 open, +1 closed).
  ``None`` holds the last command.
- **Arm servo model:** the robot tracks joint positions with gravity compensation (set when the
  scene is built), and the IK integrates from the last commanded joint targets, so holding a pose
  does not drift.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco
import numpy as np

from deploybench.sim.ik import ArmIK
from deploybench.sim.interface import Embodiment
from deploybench.tasks._control_utils import axis_angle_quat, quat_conj, quat_mul


def _quat_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


class RobotControlMixin:
    """For envs that set ``self.sim``, ``self.scene`` and ``self.embodiment`` before :meth:`_init_robot`."""

    def _init_robot(self, control_dt: float, control_mode: str = "eef_abs_pose") -> None:
        if not math.isfinite(control_dt) or control_dt < self.sim.dt:
            raise ValueError("control period must be at least one physics step")
        self.control_dt = control_dt
        self.metadata = dict(self.metadata, control_hz=round(1 / control_dt))
        self._steps_per_control = round(control_dt / self.sim.dt)
        emb: Embodiment = self.embodiment
        # robot control: IK in the card-root frame (scene.robot_pos/quat), joint targets on the prefixed joints
        self.ik = ArmIK(emb, dt_control=control_dt)
        self._mount_pos = np.asarray(self.scene.robot_pos, dtype=float)
        self._mount_quat = np.asarray(self.scene.robot_quat, dtype=float)
        self._mount_rot = _quat_mat(self._mount_quat)
        self.arm_names = tuple(a.name for a in emb.arms)
        self.robot_joints = tuple(emb.prefix + j for j in self.ik.joint_names)
        self._tcp_sites = tuple(emb.prefix + a.tcp_site for a in emb.arms)
        self._grippers = tuple(
            (emb.prefix + a.gripper_actuator, a.gripper_range) if a.gripper_actuator else None for a in emb.arms
        )
        self.set_control_mode(control_mode)
        self._gripper_cmd = np.full(len(emb.arms), -1.0)
        self._q_cmd = np.zeros(len(self.robot_joints))

    def _control_steps(self) -> int:
        """Round cumulative deadlines so fractional physics steps never accumulate drift."""
        self._control_tick += 1
        target = round(self._control_tick * self.control_dt / self.sim.dt)
        steps = target - self._physics_ticks
        self._physics_ticks = target
        return steps

    def _reset_robot_commands(self) -> None:
        self._control_tick = self._physics_ticks = 0
        self._q_cmd = self.sim.robot_joint_positions(self.robot_joints)
        self._gripper_cmd[:] = -1.0
        self._apply_grippers()

    def set_control_mode(self, mode: str) -> None:
        """Select the per-arm command layout before starting a rollout."""
        n = len(self.arm_names)
        dimensions = {"joint_pos": len(self.robot_joints) + n, "eef_delta_pose": 7 * n, "eef_abs_pose": 8 * n}
        if mode not in dimensions:
            raise ValueError(f"unsupported control mode {mode!r}")
        self.control_mode = mode
        self.action_dim = dimensions[mode]

    def _apply_action(self, action: np.ndarray | None) -> None:
        if action is None:
            return
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (self.action_dim,):
            raise ValueError(f"action must have shape ({self.action_dim},), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError("action contains non-finite values")
        if self.control_mode == "joint_pos":
            q = np.empty_like(self._q_cmd)
            grips = []
            offset = 0
            for arm in self.embodiment.arms:
                end = offset + len(arm.joints)
                q[self.ik.arm_slices[arm.name]] = a[offset:end]
                grips.append(a[end])
                offset = end + 1
            q_next = self.ik.limit_targets(self._q_cmd, q)
        else:
            delta = self.control_mode == "eef_delta_pose"
            poses = self.tcp_poses() if delta else {}
            targets = {}
            rows = a.reshape(len(self.arm_names), -1)
            for arm, row in zip(self.arm_names, rows, strict=True):
                if delta:
                    # World-frame metres and rotation vector in radians, relative to measured TCP.
                    pos, quat = poses[arm]
                    angle = np.linalg.norm(row[3:6])
                    if angle:
                        quat = quat_mul(axis_angle_quat(row[3:6] / angle, angle), quat)
                    pos = pos + row[:3]
                else:
                    pos, quat = row[:3], row[3:7]
                    if np.linalg.norm(quat) < 1e-6:
                        raise ValueError(f"arm {arm!r}: the target quaternion has zero norm")
                targets[arm] = self._to_mount(pos, quat)
            grips = rows[:, -1]
            q_next = self.ik.solve(self._q_cmd, targets)
        self._q_cmd = q_next
        self._gripper_cmd[:] = np.clip(grips, -1.0, 1.0)
        self.sim.set_robot_joint_targets(self.robot_joints, self._q_cmd)
        self._apply_grippers()

    def base_pose(self) -> np.ndarray:
        """``(x, y, yaw)`` of the fixed mount in the world (m, m, rad)."""
        q = self._mount_quat
        return np.array(
            [
                self._mount_pos[0],
                self._mount_pos[1],
                math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)),
            ]
        )

    def tcp_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Current TCP pose of every arm (world frame, wxyz)."""
        return {arm: self.sim.site_pose(site) for arm, site in zip(self.arm_names, self._tcp_sites, strict=True)}

    def commanded_tcp_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """TCP pose of every arm at the commanded joint targets (world frame, wxyz)."""
        out = {}
        for arm, (p, q) in self.ik.tcp_poses(self._q_cmd).items():
            out[arm] = (self._mount_rot @ np.asarray(p) + self._mount_pos, quat_mul(self._mount_quat, np.asarray(q)))
        return out

    def hold_action(self) -> np.ndarray:
        """An action that keeps every arm at its commanded TCP pose and gripper command."""
        out = []
        poses = self.commanded_tcp_poses() if self.control_mode == "eef_abs_pose" else {}
        for k, arm in enumerate(self.arm_names):
            if self.control_mode == "joint_pos":
                out.extend(self._q_cmd[self.ik.arm_slices[arm]])
            elif self.control_mode == "eef_delta_pose":
                out.extend([0.0] * 6)
            else:
                p, q = poses[arm]
                out.extend([*p, *q])
            out.append(self._gripper_cmd[k])
        return np.array(out)

    def _to_mount(self, pos: Sequence[float], quat: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        p = self._mount_rot.T @ (np.asarray(pos, dtype=float) - self._mount_pos)
        q = quat_mul(quat_conj(self._mount_quat), np.asarray(quat, dtype=float))
        return p, q / np.linalg.norm(q)

    def _apply_grippers(self) -> None:
        for g, cmd in zip(self._grippers, self._gripper_cmd, strict=True):
            if g is None:
                continue
            act, (open_, closed) = g
            self.sim.set_actuator(act, open_ + (cmd + 1.0) / 2.0 * (closed - open_))
