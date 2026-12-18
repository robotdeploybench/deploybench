"""Test rig of the folding box: a table, the box and kinematic spatulas that fold it (no robot).

Not a test module (leading underscore). A spatula is a thin mocap plate that slides under a flap (on the side opposite to the
fold) and rotates about that flap's crease: the same motion a gripper's lower finger makes. ``fold_sequence`` runs the
whole fold: raise the two end walls, raise the front and back walls, swing the lid over, push the tuck down.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from deploybench.tasks.box_folding.assets import folding_box as fb
from deploybench.tasks.common.assets.workcell_common import BASE_SOLVER, apply_solver

# rotation of the spatula frame (x across the crease, y away from it, z normal to the flap) in the parent frame
_R0 = {
    "back": 0.0,
    "lid": 0.0,
    "tuck": 0.0,
    "front": math.pi,
    "end_pos": -math.pi / 2,
    "end_neg": math.pi / 2,
}
_PARENT = {"end_pos": "", "end_neg": "", "front": "", "back": "", "lid": "_back", "tuck": "_lid"}
FOLD_ORDER = ("front", "back", "end_pos", "end_neg", "tuck", "lid")  # the tuck is bent before the lid swings over
# panel -> (flap held, spatula that holds it): the other hand steadies the lid on its inner side while the tuck is bent
STEADY = {"tuck": ("lid", "back")}
SIDE_INSERT = ("back",)  # the lid lies beyond this flap, so the plate enters along the crease instead of radially
SPATULA = (0.022, 0.012, 0.0025)  # half sizes: across, radial, thickness


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _axis_rot(axis, a: float) -> np.ndarray:
    x, y, z = np.asarray(axis, float)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def build_rig(params: fb.FoldingBoxParams | None = None, *, timestep: float = 0.005, spatulas: bool = True):
    """Compile a table + box (+ one mocap spatula per crease) with the project's base solver."""
    p = params or fb.FoldingBoxParams()
    d = Path(tempfile.mkdtemp(prefix="fbox-rig-"))
    fb.write_textures(d, p)
    pads = "".join(
        f'<body name="sp_{h}" mocap="true" pos="0 0 -1"><geom name="sp_{h}" type="box" size="{SPATULA[0]} {SPATULA[1]} '
        f'{SPATULA[2]}" friction="1 0.005 0.0001" solref="0.01 1" solimp="0.99 0.999 0.0005 0.5 2" rgba="0.2 0.2 0.2 1"/></body>'
        for h in fb.HINGES
        if spatulas
    )
    holder = (
        '<body name="holder" mocap="true" pos="0 0 0.004"><geom name="holder" type="box" size="0.03 0.02 0.002" '
        'friction="1 0.005 0.0001" solref="0.01 1" solimp="0.99 0.999 0.0005 0.5 2" rgba="0.3 0.3 0.3 1"/></body>'
    )  # the second hand: presses the floor to the table (a crease torque would otherwise slide a 15 g floor)
    xml = f"""<mujoco><compiler angle="degree" texturedir="{d}"/>
  <asset>{fb.asset_xml(p)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.1" friction="0.6 0.005 0.0001"/>
    {fb.body_xml(p, "fbox", (0, 0, p.board_t / 2))}
    {pads}
    {holder if spatulas else ""}
  </worldbody>
  {fb.contact_xml("fbox")}
  {fb.equality_xml(p, "fbox")}
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    apply_solver(model.opt, timestep, BASE_SOLVER)
    data = mujoco.MjData(model)
    return model, data, fb.FoldingBoxHandles(model), p


def reset(model, data, handles, pose: fb.BlankPose, p: fb.FoldingBoxParams) -> None:
    mujoco.mj_resetData(model, data)
    fb.set_pose(model, data, handles, pose, 0.0, p)
    if model.nmocap:
        i = model.body("holder").mocapid[0]
        data.mocap_pos[i] = (pose.x, pose.y, p.board_t + 0.001)
        data.mocap_quat[i] = (math.cos(pose.yaw / 2), 0, 0, math.sin(pose.yaw / 2))
    mujoco.mj_forward(model, data)


def place_spatula(
    model,
    data,
    name: str,
    panel: str,
    p: fb.FoldingBoxParams,
    phi: float,
    radial: float,
    across: float = 0.0,
    normal: float = -1.0,
) -> None:
    """Put spatula ``name`` under ``panel`` at crease angle ``phi`` and distance ``radial`` from the crease.

    The frame is built from the live pose of the panel's parent body, so it follows a box that gets nudged."""
    layout = fb._layout(p)
    parent, hpos, axis, _ = layout[panel]
    pid = model.body("body" if parent == "floor" else f"fbox_{parent}").id
    rot = data.xmat[pid].reshape(3, 3) @ fb.frame_offset(p, panel) @ _axis_rot(axis, phi) @ _rz(_R0[panel])
    offset = np.array([across, radial, normal * (p.board_t / 2 + SPATULA[2] + 0.0003)])
    pos = data.xpos[pid] + data.xmat[pid].reshape(3, 3) @ np.asarray(hpos) + rot @ offset
    i = model.body(f"sp_{name}").mocapid[0]
    data.mocap_pos[i] = pos
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    data.mocap_quat[i] = quat


def park(model, data, panel: str) -> None:
    i = model.body(f"sp_{panel}").mocapid[0]
    data.mocap_pos[i] = (0.0, 0.8 + 0.1 * fb.HINGES.index(panel), -0.5)


def run_fold(model, data, handles, p, *, record=None, hold_s: float = 5.0, order=None) -> dict:
    """Scripted fold; returns timing and the final snapshot. ``record(model, data)`` is called every physics step."""
    dt = model.opt.timestep
    log: dict = {"locks": [], "t": 0.0}

    def tick() -> None:
        mujoco.mj_step(model, data)
        for k in fb.update_locks(data, handles, p.lock_tol):
            log["locks"].append((round(log["t"], 3), k))
        log["t"] += dt
        if record is not None:
            record(model, data)

    fixed: dict[str, float] = {}

    def steady(panel) -> None:
        if panel in STEADY:
            held, pad = STEADY[panel]
            q_held = fixed.setdefault(panel, float(data.qpos[handles.qpos[held]]) + 0.02)
            place_spatula(
                model, data, pad, held, p, q_held, 0.45 * p.spans(held)[1], 0.0, +1.0
            )  # a fixed stop on the inner side

    def move(panel, phi0, phi1, r0, r1, seconds, a0=0.0, a1=0.0) -> None:
        n = max(1, int(round(seconds / dt)))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)  # smoothstep
            place_spatula(
                model, data, panel, panel, p, phi0 + (phi1 - phi0) * s, r0 + (r1 - r0) * s, a0 + (a1 - a0) * s
            )
            steady(panel)
            tick()

    for panel in order or FOLD_ORDER:
        away = p.spans(panel)[1]
        q0 = float(data.qpos[handles.qpos[panel]])
        r_in = away - 0.017  # plate covers 0.5-2.9 cm short of the flap tip (never the lid beyond a wall)
        up = fb.FOLDED + 0.05
        if panel in SIDE_INSERT:
            a_in = p.spans(panel)[0] / 2 - 0.04
            move(panel, q0, q0, r_in, r_in, 0.8, a_in + 0.07, a_in)  # slide under the flap's corner along the crease
            move(panel, q0, up, r_in, r_in, 2.0, a_in, a_in)  # swing it up (and the flap with it)
            move(panel, up, up, r_in, r_in, 0.6, a_in, a_in + 0.07)  # withdraw along the crease
        else:
            move(panel, q0, q0, away + 0.05, r_in, 0.8)  # slide under the flap's tip from outside
            move(panel, q0, up, r_in, r_in, 2.0)  # swing it up (and the flap with it)
            move(panel, up, up, r_in, away + 0.06, 0.6)  # withdraw outward
        park(model, data, panel)
        if panel in STEADY:
            park(model, data, STEADY[panel][1])
        for _ in range(int(0.3 / dt)):
            tick()
    log["t_fold"] = log["t"]
    log["snapshot_after_fold"] = fb.snapshot(model, data, handles)
    drift = 0.0
    q_ref = fb.state_vector(data, handles).copy()
    for _ in range(int(hold_s / dt)):
        tick()
        drift = max(drift, float(np.abs(fb.state_vector(data, handles)[7:] - q_ref[7:]).max()))
    log["hold_angle_drift"] = drift
    log["final"] = fb.snapshot(model, data, handles)
    return log
