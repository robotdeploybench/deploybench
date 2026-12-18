"""Newton/Steel dynamics with a MuJoCo scene mirror for IK, sites and cameras.

The mirror shares named joints, servo commands and the viewer with the default
backend. Only Steel advances time and solves contacts. Explicit state edits
(reset, park, spawn) are uploaded before the next collision query or step.
"""

from __future__ import annotations

import mujoco as mj
import newton
import numpy as np
import warp as wp

from deploybench.sim.mujoco_backend import MujocoBackend
from deploybench.sim.steel_scene import build_steel_scene, make_solver
from deploybench.sim.steel_state import FreeJointMap


@wp.kernel
def measure_contacts(
    count: wp.array[int],
    links: wp.array[int],
    poses: wp.array[wp.transform],
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    normal: wp.array[wp.vec3],
    wrench: wp.array[wp.spatial_vector],
    metrics: wp.array[wp.vec2],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = links[shape0[i]]
    b = links[shape1[i]]
    p = point0[i]
    q = point1[i]
    if a >= 0:
        p = wp.transform_point(poses[a], p)
    if b >= 0:
        q = wp.transform_point(poses[b], q)
    depth = margin0[i] + margin1[i] - wp.dot(q - p, normal[i])
    metrics[i] = wp.vec2(wp.max(depth, 0.0), wp.length(wp.spatial_top(wrench[i])))


class SteelBackend(MujocoBackend):
    name = "steel"

    def __init__(self, model: mj.MjModel, *, take_ownership: bool = False):
        if not wp.get_device().is_cuda:
            raise RuntimeError("Steel needs CUDA for robot joint friction. Use --backend mujoco on CPU.")
        super().__init__(model, take_ownership=take_ownership)
        self.world, self._links, self._geoms, self._drives = build_steel_scene(self.model, self.data)
        self._shape_bodies = model.geom_bodyid[self._geoms]
        world = self.world
        self.device_name = str(world.device)
        # Precomputed pairs ignore changes to visibility. NXN checks collision groups
        # at each step, including when a pool parks or respawns a part.
        self.pipeline = newton.CollisionPipeline(world, broad_phase="nxn", deterministic=True)
        self._contacts = self.pipeline.contacts()
        self._locks = np.flatnonzero(model.eq_obj2id < 0)
        self.solver = make_solver(world, model)
        self._observables = self.solver.observables(["contact_f"], contacts=self._contacts)
        self._metrics = wp.empty(self._contacts.rigid_contact_max, dtype=wp.vec2, device=world.device)
        self._states = (world.state(), world.state())
        self._graphs = {}
        self.control = world.control()
        self._targets = self.control.joint_target_q.numpy().copy()
        self._velocities = self.control.joint_target_qd.numpy().copy()
        self._groups = world.shape_collision_group.numpy().copy()
        self._gravity = world.body_disable_gravity.numpy().copy()
        self._lower = world.joint_limit_lower.numpy().copy()
        self._upper = world.joint_limit_upper.numpy().copy()
        self._free = FreeJointMap(model)
        self._kp = -model.actuator_biasprm[:, 1]
        self._kd = -model.actuator_biasprm[:, 2]
        self._position = self._kp > 0
        self.reset()

    def reset(self):
        super().reset()
        self._index = 0
        self._state_dirty = self._visibility_dirty = self._limits_dirty = True
        self._last_ctrl = np.full(self.model.nu, np.nan)
        self._upload()
        self.solver.reset(self._states[0])
        self._solved = False
        self._fwd_stale = True

    def _touched(self):
        super()._touched()
        self._solved = False
        self._state_dirty = True

    def set_body_visible(self, body, visible):
        if self.body_visible(body) != visible:
            super().set_body_visible(body, visible)
            self._visibility_dirty = self._state_dirty = True

    def set_equality_active(self, name, active):
        if self.model.eq_obj2id[self._eqid(name)] >= 0:
            raise NotImplementedError("Steel's gripper mimic is fixed at compilation")
        super().set_equality_active(name, active)
        self._limits_dirty = True

    def _upload(self):
        if self._visibility_dirty:
            groups, gravity = self._groups.copy(), self._gravity.copy()
            for b in self._hidden:
                groups[self._shape_bodies == b] = 0
                if self._links[b] >= 0:
                    gravity[self._links[b]] = True
            self.world.shape_collision_group.assign(groups)
            self.world.body_disable_gravity.assign(gravity)
            self._visibility_dirty = False
        if self._limits_dirty and self._locks.size:
            # An engaged fold latch constrains the crease to a single angle.
            lo, hi = self._lower.copy(), self._upper.copy()
            for i in self._locks:
                if self.data.eq_active[i]:
                    d = self.model.jnt_dofadr[self.model.eq_obj1id[i]]
                    lo[d] = hi[d] = self.model.eq_data[i, 0]
            self.world.joint_limit_lower.assign(lo)
            self.world.joint_limit_upper.assign(hi)
            self._limits_dirty = False
        if self._state_dirty:
            state = self._states[self._index]
            q, v = self.world.joint_q.numpy().copy(), self.world.joint_qd.numpy().copy()
            q[: self.model.nq], v[: self.model.nv] = self.data.qpos, self.data.qvel
            self._free.convert(q, v, self.model.body_ipos, to_steel=True)
            state.joint_q.assign(q)
            state.joint_qd.assign(v)
            newton.eval_fk(self.world, state.joint_q, state.joint_qd, state)
            self._state_dirty = False

    def integration_state(self):
        """Snapshot live Newton coordinates and mutable model inputs for reset checks."""
        self._upload()
        state = self._states[self._index]
        return {
            "q": state.joint_q.numpy(),
            "qd": state.joint_qd.numpy(),
            "collision": self.world.shape_collision_group.numpy(),
            "gravity": self.world.body_disable_gravity.numpy(),
            "lower": self.world.joint_limit_lower.numpy(),
            "upper": self.world.joint_limit_upper.numpy(),
        }

    def _apply_controls(self):
        if np.array_equal(self._last_ctrl, self.data.ctrl):
            return
        m = self.model
        self._last_ctrl[:] = self.data.ctrl
        ctrl = np.where(m.actuator_ctrllimited, np.clip(self.data.ctrl, *m.actuator_ctrlrange.T), self.data.ctrl)
        drive = m.actuator_gainprm[:, 0] * ctrl
        pos = self._position
        self._targets[m.jnt_qposadr[self._drives[pos]]] = drive[pos] / self._kp[pos]
        self.control.joint_target_q.assign(self._targets)
        if not pos.all():
            self._velocities[m.jnt_dofadr[self._drives[~pos]]] = drive[~pos] / self._kd[~pos]
            self.control.joint_target_qd.assign(self._velocities)

    def step(self, n=1):
        if n <= 0:
            return
        self._upload()
        self._apply_controls()
        for _ in range(n):
            # Each graph owns one direction of the double buffer.
            if self._index not in self._graphs:
                src, dst = self._states[self._index], self._states[1 - self._index]
                with wp.ScopedCapture(device=self.world.device) as capture:
                    self.pipeline.collide(src, self._contacts)
                    self.solver.step(src, dst, self.control, self._contacts, self.dt, observables=self._observables)
                    # Contact witnesses are local to the pre-step poses, including for batched steps.
                    c = self._contacts
                    wp.launch(
                        measure_contacts,
                        dim=c.rigid_contact_max,
                        inputs=[
                            c.rigid_contact_count,
                            self.world.shape_body,
                            src.body_q,
                            c.rigid_contact_shape0,
                            c.rigid_contact_shape1,
                            c.rigid_contact_point0,
                            c.rigid_contact_point1,
                            c.rigid_contact_margin0,
                            c.rigid_contact_margin1,
                            c.rigid_contact_normal,
                            self._observables.contact_f,
                        ],
                        outputs=[self._metrics],
                        device=self.world.device,
                    )
                self._graphs[self._index] = capture.graph
            wp.capture_launch(self._graphs[self._index])
            self._index = 1 - self._index
        self.solver.check_constraint_capacity()
        state = self._states[self._index]
        q, v = self.data.qpos, self.data.qvel
        q[:] = state.joint_q.numpy()[: self.model.nq]
        v[:] = state.joint_qd.numpy()[: self.model.nv]
        if not (np.isfinite(q).all() and np.isfinite(v).all()):
            raise FloatingPointError("non-finite Steel state")
        self._free.convert(q, v, self.model.body_ipos, to_steel=False)
        self.data.time += n * self.dt
        self._kin_stale, self._fwd_stale = True, False
        self._solved = True

    def _contact_count(self):
        c = self._contacts
        n = int(c.rigid_contact_count.numpy()[0])
        if n > c.rigid_contact_max:
            raise RuntimeError("Steel contact buffer overflow")
        return n

    def _geom_pairs(self, n):
        c = self._contacts
        bodies = self._shape_bodies
        for i, (s, t) in enumerate(
            zip(c.rigid_contact_shape0[:n].numpy(), c.rigid_contact_shape1[:n].numpy(), strict=True)
        ):
            a, b = bodies[s], bodies[t]
            if a not in self._hidden and b not in self._hidden:
                yield i, self._geoms[s], self._geoms[t]

    def geom_contact_metrics(self):
        """Yield geom IDs, solver penetration (m) and force magnitude (N) per solved point."""
        if not self._solved or self._fwd_stale:
            raise RuntimeError("contact metrics require a solved Steel step")
        n = self._contact_count()
        if n:
            metrics = self._metrics[:n].numpy()
            if not np.isfinite(metrics).all():
                raise FloatingPointError("non-finite Steel contact metrics")
            for i, a, b in self._geom_pairs(n):
                yield a, b, float(metrics[i, 0]), float(metrics[i, 1])

    def _body_pair(self, a, b):
        first, second = self._geom_bodies[a], self._geom_bodies[b]
        return (first, second) if first <= second else (second, first)

    def contact_metrics(self):
        for a, b, depth, force in self.geom_contact_metrics():
            yield self._body_pair(a, b), depth, force

    def contacts(self):
        if self._fwd_stale:
            self._upload()
            self.pipeline.collide(self._states[self._index], self._contacts)
            self._solved = False
            self._fwd_stale = False
        n = self._contact_count()
        return sorted({self._body_pair(a, b) for _, a, b in self._geom_pairs(n)}) if n else []

    def close(self):
        self._graphs.clear()
        super().close()
