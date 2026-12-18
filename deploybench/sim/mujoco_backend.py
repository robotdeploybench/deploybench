"""MuJoCo implementation of :class:`deploybench.sim.interface.SimBackend`.

One compiled ``MjModel`` (task scene + Menagerie robot) and one ``MjData``. Design choices:

- joint servos are MuJoCo actuators (position with ``kv``, or velocity); ``drive_joint`` turns a
  (q, qd) target into the control of whatever servo sits on the joint, so a position actuator
  with damping gets velocity feedforward without a second actuator;
- hidden bodies leave both rendering and collision: their geoms move to group 5 (not drawn by
  default), get alpha 0 and contype = conaffinity = 0; a hidden free body would then fall
  forever, so its weight is cancelled with ``xfrc_applied`` until it is shown again. Hiding edits
  model fields, so the backend owns its model (``backend.model``) and copies it by default: backends
  built from one compiled model never see each other's hidden bodies;
- poses are read from ``xpos``/``xquat`` after a lazy ``mj_kinematics`` (after ``mj_step`` they
  describe the state at the start of the step, one step behind ``qpos``);
- offscreen rendering uses ``mujoco.Renderer`` (one per image size, reused); on a headless
  machine set ``MUJOCO_GL=egl`` before MuJoCo is imported.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import mujoco
import numpy as np

_HIDDEN_GROUP = mujoco.mjNGROUP - 1  # geom group the default render options leave out


class MujocoBackend:
    """Single-environment MuJoCo backend on a compiled scene."""

    name = "mujoco"

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData | None = None, *, take_ownership: bool = False
    ) -> None:
        self.model = model if take_ownership else copy.copy(model)
        self.data = data if data is not None else mujoco.MjData(self.model)
        self.dt = float(model.opt.timestep)
        self._jnt: dict[str, int] = {}
        self._body: dict[str, int] = {}
        self._servo: dict[int, list[int]] = {}  # joint id -> actuator ids with a joint transmission
        for a in range(model.nu):
            if (
                model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                and model.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                and model.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
            ):
                self._servo.setdefault(int(model.actuator_trnid[a, 0]), []).append(a)
        # Only cache the most recent selection. Models can contain many distinct
        # subsets, but observations repeatedly read the same names in the same order.
        self._pose_names = self._joint_names = None
        self._geom_bodies = tuple(model.body(int(i)).name for i in model.geom_bodyid)
        self._hidden: dict[int, np.ndarray] = {}  # body id -> saved (contype, conaffinity, group, alpha) per geom
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        mujoco.mj_forward(self.model, self.data)
        self._kin_stale = False  # xpos/site/camera poses behind qpos (after a step or a teleport)
        self._fwd_stale = False  # contacts behind qpos (only after the user wrote the state)

    # ------------------------------------------------------------------ ids

    def _jid(self, joint: str) -> int:
        j = self._jnt.get(joint)
        if j is None:
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if j < 0:
                raise KeyError(f"no joint {joint!r} in the model")
            self._jnt[joint] = j
        return j

    def _bid(self, body: str) -> int:
        b = self._body.get(body)
        if b is None:
            b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            if b < 0:
                raise KeyError(f"no body {body!r} in the model")
            self._body[body] = b
        return b

    def _free_adr(self, body: str) -> tuple[int, int, int]:
        b = self._bid(body)
        j = self.model.body_jntadr[b]
        if j < 0 or self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"body {body!r} has no free joint")
        return b, int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])

    def _sync_kinematics(self) -> None:
        if self._kin_stale:
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            self._kin_stale = False

    def _touched(self) -> None:
        self._kin_stale = self._fwd_stale = True

    # ------------------------------------------------------------------ time

    def step(self, n: int = 1) -> None:
        if n <= 0:
            return
        if n == 1:
            mujoco.mj_step(self.model, self.data)
        else:
            mujoco.mj_step(self.model, self.data, nstep=n)
        self._kin_stale, self._fwd_stale = True, False

    def time(self) -> float:
        return float(self.data.time)

    def set_time(self, t: float) -> None:
        self.data.time = float(t)

    def reset(self) -> None:
        """Return to the state right after construction: hidden bodies restored, MjData reset.

        A session must not inherit solver state (warm start, sleeping islands, velocities) from
        the previous one, or the same seed would not reproduce the same session.
        """
        for b in list(self._hidden):
            self.set_body_visible(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b), True)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._kin_stale = self._fwd_stale = False

    # ------------------------------------------------------------------ joints

    def joint_position(self, joint: str) -> float:
        return float(self.data.qpos[self.model.jnt_qposadr[self._jid(joint)]])

    def joint_velocity(self, joint: str) -> float:
        return float(self.data.qvel[self.model.jnt_dofadr[self._jid(joint)]])

    def set_joint_state(self, joint: str, q: float, qd: float = 0.0) -> None:
        j = self._jid(joint)
        self.data.qpos[self.model.jnt_qposadr[j]] = q
        self.data.qvel[self.model.jnt_dofadr[j]] = qd
        self._touched()

    def _servo_ctrl(self, joint: str, q: float, qd: float, position_only: bool) -> None:
        """Set the servo(s) on ``joint`` so that force = kp (q - q_j) + kv (qd - qd_j).

        For an affine-bias actuator, force = gain ctrl + b1 q_j + b2 qd_j with kp = -b1, kv = -b2,
        hence ctrl = (kp q + kv qd) / gain: a position servo with damping gets velocity
        feedforward, a velocity servo (b1 = 0) gets ctrl = qd.
        """
        acts = self._servo.get(self._jid(joint), ())
        m = self.model
        done = False
        for a in acts:
            kp, kv, gain = -m.actuator_biasprm[a, 1], -m.actuator_biasprm[a, 2], m.actuator_gainprm[a, 0]
            if position_only and kp <= 0:
                continue
            self.data.ctrl[a] = (kp * q + kv * qd) / gain
            done = True
        if not done:
            raise KeyError(f"no {'position ' if position_only else ''}servo actuator on joint {joint!r}")

    def drive_joint(self, joint: str, q_target: float, qd_target: float = 0.0) -> None:
        self._servo_ctrl(joint, q_target, qd_target, position_only=False)

    # ------------------------------------------------------------------ constraints

    def _eqid(self, name: str) -> int:
        e = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if e < 0:
            raise KeyError(f"no equality constraint {name!r} in the model")
        return e

    def equality_active(self, name: str) -> bool:
        return bool(self.data.eq_active[self._eqid(name)])

    def set_equality_active(self, name: str, active: bool) -> None:
        """Switch a named equality constraint (a task machinery lock, e.g. a box crease's snap lock) on or off."""
        self.data.eq_active[self._eqid(name)] = 1 if active else 0
        self._fwd_stale = True

    # ------------------------------------------------------------------ free bodies

    def body_poses(self, bodies: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        self._sync_kinematics()
        names = tuple(bodies)
        if self._pose_names != names:
            self._pose_ids = np.array([self._bid(b) for b in names], dtype=np.intp)
            self._pose_names = names
        # NumPy advanced indexing already gives the caller independent arrays.
        return self.data.xpos[self._pose_ids], self.data.xquat[self._pose_ids]

    def set_body_pose(self, body: str, pos: np.ndarray, quat: np.ndarray) -> None:
        b, qa, da = self._free_adr(body)
        q = np.asarray(quat, dtype=float)
        self.data.qpos[qa : qa + 3] = pos
        self.data.qpos[qa + 3 : qa + 7] = q / np.linalg.norm(q)
        self.data.qvel[da : da + 6] = 0.0
        # A pose write alone leaves a sleeping free body suspended after a re-drop.
        # MuJoCo wakes the entire island on a nonzero velocity in the forward pass.
        # Restore rest before any time integration, without editing the island lists.
        if self.model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
            tree = self.model.body_treeid[b]
            if self.data.tree_asleep[tree] >= 0:
                self.data.qvel[da + 2] = -np.finfo(float).eps
                try:
                    mujoco.mj_forward(self.model, self.data)
                finally:
                    self.data.qvel[da + 2] = 0.0
            else:
                # An awake tree one step from sleep must also restart its quiet timer.
                self.data.tree_asleep[tree] = -(mujoco.mjMINAWAKE + 1)
        self._touched()

    def set_body_visible(self, body: str, visible: bool) -> None:
        b = self._bid(body)
        m = self.model
        geoms = np.arange(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
        if not visible and b not in self._hidden:
            self._hidden[b] = np.stack(
                [m.geom_contype[geoms], m.geom_conaffinity[geoms], m.geom_group[geoms], m.geom_rgba[geoms, 3]], axis=1
            )
            m.geom_contype[geoms] = 0
            m.geom_conaffinity[geoms] = 0
            m.geom_group[geoms] = _HIDDEN_GROUP
            m.geom_rgba[geoms, 3] = 0.0
            if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
                self.data.xfrc_applied[b, :3] = -m.body_subtreemass[b] * m.opt.gravity  # float in place
                self.data.qvel[m.body_dofadr[b] : m.body_dofadr[b] + 6] = 0.0
        elif visible and b in self._hidden:
            saved = self._hidden.pop(b)
            m.geom_contype[geoms] = saved[:, 0].astype(np.int32)
            m.geom_conaffinity[geoms] = saved[:, 1].astype(np.int32)
            m.geom_group[geoms] = saved[:, 2].astype(np.int32)
            m.geom_rgba[geoms, 3] = saved[:, 3]
            self.data.xfrc_applied[b] = 0.0
        self._fwd_stale = True

    def body_speeds(self, bodies: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(bodies))
        for k, b in enumerate(bodies):
            _, _, da = self._free_adr(b)
            out[k] = np.abs(self.data.qvel[da : da + 6]).max()
        return out

    def set_sleep_tolerance(self, tolerance: float) -> float:
        prev = float(self.model.opt.sleep_tolerance)
        self.model.opt.sleep_tolerance = float(tolerance)
        return prev

    def body_visible(self, body: str) -> bool:
        return self._bid(body) not in self._hidden

    # ------------------------------------------------------------------ robot

    def robot_joint_positions(self, joints: Sequence[str]) -> np.ndarray:
        names = tuple(joints)
        if self._joint_names != names:
            ids = np.array([self._jid(j) for j in names], dtype=np.intp)
            self._qpos_adr = self.model.jnt_qposadr[ids]
            self._joint_names = names
        return self.data.qpos[self._qpos_adr]

    def set_robot_joint_targets(self, joints: Sequence[str], q: np.ndarray) -> None:
        for j, qj in zip(joints, np.asarray(q, dtype=float), strict=True):
            self._servo_ctrl(j, float(qj), 0.0, position_only=True)

    def set_actuator(self, actuator: str, value: float) -> None:
        a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator)
        if a < 0:
            raise KeyError(f"no actuator {actuator!r} in the model")
        self.data.ctrl[a] = value

    def site_pose(self, site: str) -> tuple[np.ndarray, np.ndarray]:
        s = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site)
        if s < 0:
            raise KeyError(f"no site {site!r} in the model")
        self._sync_kinematics()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[s])
        return self.data.site_xpos[s].copy(), quat

    # ------------------------------------------------------------------ contacts / rendering

    def contacts(self) -> list[tuple[str, str]]:
        if self._fwd_stale:
            mujoco.mj_forward(self.model, self.data)
            self._kin_stale = self._fwd_stale = False
        if not self.data.ncon:
            return []
        pairs = set()
        names = self._geom_bodies
        # Read the three packed fields once instead of creating a Python
        # contact wrapper and two NumPy scalars for every point in a manifold.
        c = self.data.contact
        for g, h, excluded in zip(c.geom1.tolist(), c.geom2.tolist(), c.exclude.tolist(), strict=True):
            if excluded:
                continue
            a, b = names[g], names[h]
            pairs.add((a, b) if a <= b else (b, a))
        return sorted(pairs)

    def render(self, camera: str, width: int = 640, height: int = 480) -> np.ndarray:
        r = self._renderers.get((width, height))
        if r is None:
            r = self._renderers[(width, height)] = mujoco.Renderer(self.model, height=height, width=width)
        self._sync_kinematics()
        r.update_scene(self.data, camera=camera)
        # Without an out buffer Renderer.render allocates a new RGB array.
        return r.render()

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
