"""Evidence shared by all systems after settling, before a policy sees the order."""

import hashlib
import json

import numpy as np

# These fields govern the next machine event or acceptance decision outside MuJoCo.
# Require them explicitly so a changed task cannot silently lose a reset check.
_MECHANISMS = {
    "ArtichokeLoading-v0": ("index_count", "time_to_next_index", "pending"),
    "BoxPacking-v0": ("carton_present", "_home", "_packed", "_owed"),
    "ScrewSorting-v0": ("_kind", "_batch", "_judged_in", "compartment_kind"),
    "CamshaftTending-v0": ("rack_stock", "_source_rack", "_v", "_cross_seen", "_wrap_seen", "loaded_by_rack"),
    "BoxFolding-v0": ("_jig", "_init", "_locked", "_up", "_stages"),
}

# The compiled model can differ even when every generalized coordinate agrees.
_PHYSICS = (
    "body_mass", "body_inertia", "body_pos", "body_quat", "body_gravcomp",
    "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
    "geom_contype", "geom_conaffinity", "geom_group", "geom_rgba",
    "dof_damping", "dof_frictionloss", "jnt_stiffness", "jnt_range", "eq_data",
    "actuator_ctrlrange", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm",
)  # fmt: skip


def _integration_state(sim):
    import mujoco

    # Includes clock, positions, velocities, warm start, actuator state, servo
    # targets, applied forces, locks and mocap. Sleeping trees are separate.
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(sim.model, spec))
    mujoco.mj_getState(sim.model, sim.data, state, spec)
    return state


def _encode(value):
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("non-finite initial scene")
        return (value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"unsupported scene data: {type(value).__name__}")


def scene_hash(env) -> str:
    """Compare exact simulator and workcell state independently of controller and action mode."""
    sim, p = env.sim, env.process
    opt = sim.model.opt
    scene = dict(
        task=env.task_id,
        config=env.cfg.to_dict(),
        options=(opt.timestep, opt.gravity, opt.integrator, opt.solver, opt.iterations),
        physics={name: getattr(sim.model, name) for name in _PHYSICS},
        integration=_integration_state(sim),
        sleeping=sim.data.tree_asleep,
        targets=(env._q_cmd, env._gripper_cmd),
        process=(p.time, p.active, p.counts, p.rng.bit_generator.state),
        mechanism={name: getattr(p, name) for name in _MECHANISMS[env.task_id]},
    )
    if getattr(env, "backend_name", None) == "steel":
        scene["steel"] = sim.integration_state()
    encoded = json.dumps(scene, default=_encode, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()
