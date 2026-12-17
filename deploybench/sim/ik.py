"""Backend-independent inverse kinematics for catalogued robots (mink).

The controller runs mink on a MuJoCo model of the robot alone (``robot_spec(emb)`` compiled with
no scene), so it never depends on the task scene or on the physics backend: the same joint
targets can drive any backend. Each :meth:`ArmIK.solve` is one differential-IK step of length
``dt_control`` from the measured joint positions, which makes the per-step joint-speed limit
exact (|dq| <= max_joint_speed * dt_control) and keeps the controller stateless.

Frames and names:
- targets are TCP poses (pos, wxyz quat) in the robot frame, i.e. the card-root frame (the
  robot-only model's world frame), keyed by ``ArmSpec.name``. In a scene the card root sits at
  ``embodiments.build.card_root_pose(emb, station_pos, station_quat)``, i.e. the station pose given
  to ``attach_robot`` composed with ``Embodiment.mount``: map world targets through its inverse;
- joint vectors follow :attr:`ArmIK.joint_names`: the arms in card order, each base to tip,
  robot-local names (with the instance prefix of a multi-copy card; prepend ``Embodiment.prefix``
  for scene names).
Gripper joints are frozen at their home value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import daqp
import mink
import mujoco
import numpy as np

from deploybench.embodiments.build import home_qpos, robot_spec
from deploybench.sim.interface import Embodiment

Pose = tuple[Sequence[float], Sequence[float]]  # (pos xyz, quat wxyz)


def _ik_model(emb: Embodiment) -> mujoco.MjModel:
    # Only the controller's private copy is used for kinematics alone. Keep
    # the full robot_spec for mounting, rendering and sensor observations.
    spec = robot_spec(emb)
    spec.compiler.discardvisual = True
    return spec.compile()


def joint_speed_limits(emb: Embodiment) -> dict[str, float]:
    """Per-joint speed cap (rad/s or m/s): ``ArmSpec.max_joint_speed``, tightened by ``extra["joint_speed_limits"]``."""
    table = emb.extra.get("joint_speed_limits", {})
    return {j: min(arm.max_joint_speed, table.get(j, np.inf)) for arm in emb.arms for j in arm.joints}


class _DaqpWorkspace:
    """Reuse the constant rows of ArmIK's dense Mink problem, never a previous solution.

    For slide and hinge joints the limit Jacobians and the posture Jacobian
    are constant. Only the two position bounds depend on q. Use the exact
    DAQP inputs of qpsolvers (inequalities first, then frozen DOFs) so no
    rows are dropped, reordered, or converted into box constraints.
    """

    def __init__(self, ik: ArmIK) -> None:
        c = ik.configuration
        # Use Mink to build the rows in its native order. Configuration limits
        # precede speed limits, followed by equalities freezing the non-arm DOFs.
        qp = mink.build_ik(c, ik._tasks, ik.dt, ik.damping, ik._limits, ik._constraints)
        self.rows = np.vstack((qp.G, qp.A)) if qp.A is not None else qp.G
        self.bounds = np.concatenate((qp.h, qp.b)) if qp.b is not None else qp.h
        self.lo = np.full_like(self.bounds, -1e30)
        self.sense = np.zeros(self.bounds.size, dtype=np.intc)
        self.sense[qp.h.size :] = 5  # DAQP active, immutable equality
        limit = ik._limits[0]
        self.indices = limit.indices
        self.upper = limit.upper[self.indices]
        self.lower = limit.lower[self.indices]
        self.gain = limit.gain
        self.n = self.indices.size
        self.dt = ik.dt
        self.jacobian = np.empty((6 * len(ik._frame_tasks) + c.nv, c.nv))
        self.error = np.empty(len(self.jacobian))
        self.jacobian[-c.nv :] = ik._posture.compute_qp_residual(c)[0]

    def solve(self, ik: ArmIK) -> np.ndarray:
        c = ik.configuration
        c.check_limits(safety_break=False)
        q = c.data.qpos[self.indices]
        self.bounds[: self.n] = self.gain * (self.upper - q)
        self.bounds[self.n : 2 * self.n] = self.gain * (q - self.lower)

        # Preserve Mink's residual order and single BLAS products bit for bit.
        W, e = self.jacobian, self.error
        mu = 0.0
        for i, task in enumerate(ik._frame_tasks.values()):
            sl = slice(6 * i, 6 * i + 6)
            W[sl], e[sl], lm = task.compute_qp_residual(c)
            mu += lm
        # ArmIK builds a zero-LM posture task, so only its residual changes.
        post = ik._posture
        e[-c.nv :] = post.cost * (-post.gain * post.compute_error(c))
        H = W.T @ W
        cost = -(e @ W)
        H.flat[:: c.nv + 1] += ik.damping + mu
        x, _, status, _ = daqp.solve(H, cost, self.rows, self.bounds, self.lo, self.sense)
        if status <= 0:
            raise mink.NoSolutionFound("daqp")
        return x / ik.dt


class ArmIK:
    """TCP-pose IK for all arms of an embodiment, solved jointly (one QP) with mink.

    Tasks: one frame task per arm (its TCP site) and a posture task toward home that settles the
    redundant degrees of freedom; Levenberg-Marquardt damping keeps steps bounded near
    singularities. Constraints: joint limits, the per-joint speed limit, and frozen non-arm joints.
    mink does not project the posture task into the null space, so it biases the TCP slightly;
    its cost is kept low (1e-3 leaves < 1 mm on the 6-DOF ALOHA arms, ~0 on 7-DOF arms).
    """

    def __init__(
        self,
        emb: Embodiment,
        dt_control: float = 0.05,
        *,
        position_cost: float = 1.0,
        orientation_cost: float = 1.0,
        posture_cost: float = 1e-3,
        lm_damping: float = 1.0,
        damping: float = 1e-3,
        solver: str = "daqp",
    ) -> None:
        if dt_control <= 0:
            raise ValueError("dt_control must be positive")
        self.emb = emb
        self.dt = float(dt_control)
        self.solver = solver
        self.damping = float(damping)
        self.model = _ik_model(emb)
        m = self.model

        self.joint_names: tuple[str, ...] = tuple(j for arm in emb.arms for j in arm.joints)
        self.arm_slices: dict[str, slice] = {}
        start = 0
        for arm in emb.arms:
            self.arm_slices[arm.name] = slice(start, start + len(arm.joints))
            start += len(arm.joints)
        jids = [m.joint(n).id for n in self.joint_names]
        self._qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self._dadr = np.array([m.jnt_dofadr[j] for j in jids])
        limited = np.array([bool(m.jnt_limited[j]) for j in jids])
        self.lower = np.where(limited, m.jnt_range[jids, 0], -np.inf)
        self.upper = np.where(limited, m.jnt_range[jids, 1], np.inf)
        speeds = joint_speed_limits(emb)
        self.max_speed = np.array([speeds[n] for n in self.joint_names])
        self.max_step = self.max_speed * self.dt

        # Full configuration: reference pose, home keyframe on top; non-arm joints stay there.
        self._q_full = m.qpos0.copy()
        home = home_qpos(emb)
        for name, value in home.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self._q_full[m.jnt_qposadr[jid]] = value
        self.home = self._q_full[self._qadr].copy()

        self.configuration = mink.Configuration(m)
        self._frame_tasks = {
            arm.name: mink.FrameTask(
                frame_name=arm.tcp_site,
                frame_type="site",
                position_cost=position_cost,
                orientation_cost=orientation_cost,
                lm_damping=lm_damping,
            )
            for arm in emb.arms
        }
        posture = mink.PostureTask(m, cost=posture_cost)
        posture.set_target(self._q_full.copy())
        self._posture = posture
        self._tasks = [*self._frame_tasks.values(), posture]
        self._limits = [mink.ConfigurationLimit(m), mink.VelocityLimit(m, speeds)]
        arm_dofs = set(self._dadr.tolist())
        frozen = [i for i in range(m.nv) if i not in arm_dofs]
        self._constraints = [mink.DofFreezingTask(m, dof_indices=frozen)] if frozen else []

        self._workspace: _DaqpWorkspace | None = None

    def solve(self, q_now: np.ndarray, targets: Mapping[str, Pose | None]) -> np.ndarray:
        """Joint position targets for the next control step, ordered as :attr:`joint_names`.

        ``targets`` maps arm names to TCP poses in the robot frame; an arm that is missing (or
        ``None``) holds its current TCP pose. The result stays within the joint limits and within
        ``max_step`` of ``q_now`` (if ``q_now`` is already outside a limit, the speed limit wins
        and the joint is brought back at full speed).
        """
        q_now = np.asarray(q_now, dtype=float)
        if q_now.shape != (len(self.joint_names),):
            raise ValueError(f"q_now must have shape ({len(self.joint_names)},), got {q_now.shape}")
        unknown = set(targets) - set(self._frame_tasks)
        if unknown:
            raise KeyError(f"unknown arm(s) {sorted(unknown)}; arms: {list(self._frame_tasks)}")
        q_in = q_now.clip(self.lower, self.upper)
        self._set_configuration(q_in)
        for arm, task in self._frame_tasks.items():
            target = targets.get(arm)
            if target is None:
                task.set_target_from_configuration(self.configuration)
            else:
                pos, quat = target
                quat = np.asarray(quat, dtype=float)
                pos = np.asarray(pos, dtype=float)
                if pos.shape != (3,) or quat.shape != (4,):
                    raise ValueError("expected TCP position (3,) and quaternion (4,)")
                # A new SE3 owns the concatenated pose, so a second defensive copy is unnecessary.
                task.transform_target_to_world = mink.SE3(np.concatenate((quat / np.linalg.norm(quat), pos)))
        try:
            # nq == nv excludes ball and free joints. The generic path also supports other solvers.
            if self.solver == "daqp" and self.model.nq == self.model.nv and len(self._limits[0].indices):
                if self._workspace is None or self._workspace.dt != self.dt:
                    self._workspace = _DaqpWorkspace(self)
                v = self._workspace.solve(self)
            else:
                v = mink.solve_ik(
                    self.configuration,
                    self._tasks,
                    self.dt,
                    self.solver,
                    damping=self.damping,
                    limits=self._limits,
                    constraints=self._constraints,
                )
            dq = (v[self._dadr] * self.dt).clip(-self.max_step, self.max_step)
        except mink.NoSolutionFound:
            dq = np.zeros_like(q_in)  # infeasible step (should not happen with these limits): hold
        return self.limit_targets(q_now, q_in + dq)

    def limit_targets(self, q_now: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Apply the same joint range and per-tick speed limits to all control modes."""
        q_next = target.clip(self.lower, self.upper)
        return q_next.clip(q_now - self.max_step, q_now + self.max_step)

    def tcp_poses(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Forward kinematics: ``{arm: (pos, quat wxyz)}`` of each TCP in the robot frame."""
        self._set_configuration(np.asarray(q, dtype=float))
        out = {}
        for arm in self.emb.arms:
            T = self.configuration.get_transform_frame_to_world(arm.tcp_site, "site")
            out[arm.name] = (T.translation().copy(), T.rotation().wxyz.copy())
        return out

    def _set_configuration(self, q_arms: np.ndarray) -> None:
        self._q_full[self._qadr] = q_arms
        self.configuration.update(self._q_full)
