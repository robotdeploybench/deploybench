"""Translate the compiled collision model, including in-memory assets, into Newton.

Keep the MuJoCo tree order so joint coordinates and velocities have the same
addresses. Static fixtures are world shapes. Fixed children of moving links
(e.g. wrist cameras and pads) keep their mass and their own collision identity.
"""

from __future__ import annotations

import mujoco as mj
import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel


def _transform(pos, quat=(1, 0, 0, 0)):
    w, x, y, z = quat
    return wp.transform(wp.vec3(*pos), wp.quat(x, y, z, w))


def _rotation(quat):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def _shape(builder, model, geom, link, pose):
    g = model.geom(geom)
    cfg = builder.ShapeConfig(density=0.0, mu=float(g.friction[0]), gap=0.0001, margin=float(g.margin[0]))
    # Steel's angular contact rows apply to free parts against other free
    # parts or fixtures. Preserve the MJCF friction lengths on those shapes.
    body = model.geom_bodyid[geom]
    joint = model.body_jntadr[body]
    if joint >= 0 and model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE and model.geom_condim[geom] >= 4:
        cfg.mu_torsional = float(g.friction[1])
        cfg.mu_rolling = float(g.friction[2])
        cfg.friction_mode = (
            newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
            if model.geom_condim[geom] == 6
            else newton.ShapeFrictionMode.SLIDING_TORSIONAL
        )
    args = dict(body=link, xform=pose, cfg=cfg)
    x, y, z = map(float, g.size)
    match model.geom_type[geom]:
        case mj.mjtGeom.mjGEOM_PLANE:
            return builder.add_shape_plane(**args, width=0, length=0)
        case mj.mjtGeom.mjGEOM_BOX:
            return builder.add_shape_box(**args, hx=x, hy=y, hz=z)
        case mj.mjtGeom.mjGEOM_SPHERE:
            return builder.add_shape_sphere(**args, radius=x)
        case mj.mjtGeom.mjGEOM_CAPSULE:
            return builder.add_shape_capsule(**args, radius=x, half_height=y)
        case mj.mjtGeom.mjGEOM_CYLINDER:
            return builder.add_shape_cylinder(**args, radius=x, half_height=y)
        case mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            hull = newton.Mesh(
                model.mesh_vert[v : v + model.mesh_vertnum[mesh]],
                model.mesh_face[f : f + model.mesh_facenum[mesh]].ravel(),
                compute_inertia=False,
            )
            return builder.add_shape_convex_hull(**args, mesh=hull)
        case _:
            raise NotImplementedError(f"Steel: unsupported collision geometry {g.name!r} ({g.type})")


def _transmissions(m):
    """Map each servo to its joint. The Robotiq tendon averages two 1:1 coupled drivers."""
    drives = m.actuator_trnid[:, 0].copy()
    for a in range(m.nu):
        if m.actuator_trntype[a] == mj.mjtTrn.mjTRN_TENDON:
            t = drives[a]
            i = m.tendon_adr[t]
            pair = m.wrap_objid[i : i + 2]
            coupled = any(
                m.eq_type[k] == mj.mjtEq.mjEQ_JOINT
                and {m.eq_obj1id[k], m.eq_obj2id[k]} == set(pair)
                and np.array_equal(m.eq_data[k, :5], [0, 1, 0, 0, 0])
                for k in range(m.neq)
            )
            if m.tendon_num[t] != 2 or not coupled or not np.all(m.wrap_prm[i : i + 2] == 0.5):
                raise NotImplementedError("Steel requires a symmetric tendon on two coupled joints")
            drives[a] = pair[0]
        elif m.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT:
            raise NotImplementedError(f"Steel: unsupported transmission on {m.actuator(a).name}")
    if (
        np.any(m.actuator_gear[:, 0] != 1)
        or len(set(drives)) != m.nu
        or np.any(m.actuator_biasprm[:, 1:3].max(axis=1) > 0)
        or np.any(np.all(m.actuator_biasprm[:, 1:3] == 0, axis=1))
    ):
        raise NotImplementedError("Steel requires one unit-gear position or velocity servo per driven joint")
    return drives


def _axis_options(model, j, actuators):
    dof = model.jnt_dofadr[j]
    opts = dict(
        axis=wp.vec3(*model.jnt_axis[j]),
        armature=float(model.dof_armature[dof]),
        damping=float(model.dof_damping[dof]),
        friction=float(model.dof_frictionloss[dof]),
        stiffness=float(model.jnt_stiffness[j]),
        rest_q=float(model.qpos_spring[model.jnt_qposadr[j]]),
    )
    if model.jnt_limited[j]:
        opts.update(limit_lower=float(model.jnt_range[j, 0]), limit_upper=float(model.jnt_range[j, 1]))
    if j in actuators:
        a = actuators[j]
        _, b1, b2 = model.actuator_biasprm[a, :3]
        opts.update(target_ke=float(-b1), target_kd=float(-b2))
        if model.actuator_forcelimited[a]:
            opts["effort_limit"] = float(model.actuator_forcerange[a, 1])
    return opts


def _joint(builder, model, body, parent, child, pose, actuators):
    count = model.body_jntnum[body]
    if not count:
        return builder.add_joint_fixed(parent, child, parent_xform=pose)
    j = model.body_jntadr[body]
    joint = model.joint(j)
    if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
        return builder.add_joint_free(child, label=joint.name)
    # The planar base translates along x and y, then rotates about its axle.
    if count > 1:
        if not np.array_equal(
            model.jnt_type[j : j + count], [mj.mjtJoint.mjJNT_SLIDE.value] * 2 + [mj.mjtJoint.mjJNT_HINGE.value]
        ):
            raise NotImplementedError("Steel supports compound joints only for planar bases")
        axes = [builder.JointDofConfig(**_axis_options(model, k, actuators)) for k in range(j, j + count)]
        anchor = _transform(model.jnt_pos[j + 2])
        return builder.add_joint_d6(
            parent,
            child,
            linear_axes=axes[:2],
            angular_axes=axes[2:],
            parent_xform=wp.transform_multiply(pose, anchor),
            child_xform=anchor,
        )
    if (
        int(model.jnt_type[j]) not in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
        or model.qpos0[model.jnt_qposadr[j]]
    ):
        raise NotImplementedError(f"Steel requires zero-reference slide or hinge joints: {joint.name}")
    add = builder.add_joint_revolute if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE else builder.add_joint_prismatic
    anchor = _transform(joint.pos)
    return add(
        parent,
        child,
        label=joint.name,
        parent_xform=wp.transform_multiply(pose, anchor),
        child_xform=anchor,
        **_axis_options(model, j, actuators),
    )


def _filters(builder, m, geoms):
    """Apply MuJoCo's welded-body, parent, exclusion and bitmask filters."""
    bodies = m.geom_bodyid[geoms]
    weld = m.body_weldid[bodies]
    parent = m.body_weldid[m.body_parentid[weld]]
    types, affinity = m.geom_contype[geoms], m.geom_conaffinity[geoms]
    excluded = {}
    for signature in m.exclude_signature.tolist():
        a, b = divmod(signature, 1 << 16)
        excluded.setdefault(b, []).append(a)
    dynamic = weld != 0
    for i, body in enumerate(bodies):
        skip = (weld == weld[i]) | ((types & affinity[i] | affinity & types[i]) == 0)
        if weld[i]:
            skip |= parent == weld[i]
        if parent[i]:
            skip |= weld == parent[i]
        for other in excluded.get(body, ()):
            skip |= bodies == other
        if not weld[i]:
            skip &= dynamic  # Static pairs never enter the solver.
        for k in np.flatnonzero(skip[:i]).tolist():
            builder.add_shape_collision_filter_pair(k, i)


def build_steel_builder(m, data):
    """Return one unfinalized station, its joint layout and the original IDs for bodies and shapes."""
    if m.npair:
        raise NotImplementedError("Steel requires implicit contact pairs")
    drives = _transmissions(m)
    actuators = {int(j): a for a, j in enumerate(drives)}
    builder = newton.ModelBuilder(gravity=m.opt.gravity)
    links = np.full(m.nbody, -1, dtype=int)
    joints = {}
    articulation = []
    world = [_transform(p, q) for p, q in zip(data.xpos, data.xquat, strict=True)]
    for b in range(1, m.nbody):
        if not m.body_weldid[b]:
            continue
        parent = int(links[m.body_parentid[b]])
        if parent == -1 and articulation:
            builder.add_articulation(articulation)
            articulation = []
        rot = _rotation(m.body_iquat[b])
        inertia = rot @ np.diag(m.body_inertia[b]) @ rot.T
        child = builder.add_link(
            xform=world[b],
            label=m.body(b).name,
            mass=float(m.body_mass[b]),
            com=wp.vec3(*m.body_ipos[b]),
            inertia=wp.mat33(*inertia.ravel()),
            lock_inertia=True,
            disable_gravity=bool(m.body_gravcomp[b]),
        )
        links[b] = child
        pose = world[b] if parent == -1 else _transform(m.body_pos[b], m.body_quat[b])
        joint = _joint(builder, m, b, parent, child, pose, actuators)
        articulation.append(joint)
        if m.body_jntnum[b]:
            joints[m.body_jntadr[b]] = joint
    if articulation:
        builder.add_articulation(articulation)
    for i, (a, b) in enumerate(zip(m.eq_obj1id, m.eq_obj2id, strict=True)):
        if m.eq_type[i] == mj.mjtEq.mjEQ_CONNECT:
            builder.add_joint_ball(
                int(links[a]),
                int(links[b]),
                parent_xform=_transform(m.eq_data[i, :3]),
                child_xform=_transform(m.eq_data[i, 3:6]),
                collision_filter_parent=False,
            )
            continue
        if m.eq_type[i] != mj.mjtEq.mjEQ_JOINT or np.any(m.eq_data[i, 2:5]):
            raise NotImplementedError("Steel supports linear joint equalities only")
        if b >= 0:
            builder.set_joint_mimic(joints[a], joints[b], coeffs=tuple(map(float, m.eq_data[i, :2])))
    geoms = np.flatnonzero(m.geom_contype | m.geom_conaffinity)
    for g in geoms:
        b = m.geom_bodyid[g]
        pose = _transform(m.geom_pos[g], m.geom_quat[g])
        if links[b] == -1:
            pose = wp.transform_multiply(world[b], pose)
        _shape(builder, m, g, int(links[b]), pose)
    _filters(builder, m, geoms)
    return builder, joints, links, geoms, drives


def _check_layout(world, m, joints, copies=1):
    """Loop closures append unused coordinates after the tree joints of each world."""
    count = world.joint_count // copies
    q, v = world.joint_coord_count // copies, world.joint_dof_count // copies
    starts = world.joint_q_start.numpy()
    speeds = world.joint_qd_start.numpy()
    for w in range(copies):
        for j, k in joints.items():
            i = w * count + k
            if (starts[i], speeds[i]) != (w * q + m.jnt_qposadr[j], w * v + m.jnt_dofadr[j]):
                raise ValueError("Steel conversion changed joint layout")


def build_steel_scene(m, data):
    """Return a Newton model and the original IDs for bodies and collision shapes."""
    builder, joints, links, geoms, drives = build_steel_builder(m, data)
    model = builder.finalize()
    _check_layout(model, m, joints)
    return model, links, geoms, drives


def build_steel_worlds(m, data, worlds):
    """Replicate the station at the origin. Entities of each copy form one contiguous block."""
    if worlds < 1:
        raise ValueError("at least one world is required")
    station, joints, links, geoms, drives = build_steel_builder(m, data)
    scene = newton.ModelBuilder(gravity=m.opt.gravity)
    scene.replicate(station, worlds)
    model = scene.finalize()
    _check_layout(model, m, joints, worlds)
    for owner in (model.shape_world, model.body_world, model.joint_world):
        ids = owner.numpy()
        if not np.array_equal(ids, np.repeat(np.arange(worlds), len(ids) // worlds)):
            raise ValueError("Steel replication changed the world layout")
    return model, links, geoms, drives


def make_solver(world, m, **overrides):
    """Solver settings shared by the single-world reference and replicated worlds."""
    # Thin articulated blanks with latching creases need simultaneous
    # drive/contact solves. With augmented drives a closing jaw can pass
    # through the sheet before the board follows the gripper.
    latched = bool(np.any(m.eq_obj2id < 0))
    # Rolling contact adds three angular constraints per point. The
    # lightest fasteners slip through a closed grasp at the default budget.
    rolling = np.any(world.shape_material_friction_mode.numpy() == newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING)
    options = dict(
        drive_mode="rows" if latched else "augmented",
        iterations=24 if latched or rolling else 12,
        enable_joint_limits=True,
        enable_joint_friction=True,
        friction_combine="max",
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        # Newton's automatic allocation tops out at 256 rows per world. Allow room for
        # simultaneous finger, workpiece and fixture contacts.
        # Keep check_constraint_capacity() active so overflow can never pass silently.
        articulation_constraint_max=512,
        free_body_constraint_max=max(512, 64 * m.njnt),
    )
    return SolverSteel(world, **(options | overrides))
