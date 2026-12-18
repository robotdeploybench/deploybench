"""Generic robot station: a T-slot aluminium frame that robots of any embodiment card mount on.

A benchmark that accepts community robots needs one fixed, documented place to mount them, so
results do not depend on a per-robot stand tuned to ease the task. The top surface defines the
station frame: z = 0 on top, +x towards the machine, +z up, the floor at z = -height. The deck is
only as large as the robot bases need: it is centred in y and ends ``front`` metres from the
origin on the machine side (by default it is centred in x too).
A card carries its own pose on the station (``Embodiment.mount``); the task layout fixes where
the station stands.

The frame is what an industrial cell would use: a deck of flat 40 x 120 profiles with two
slots each running along y, 40 x 40 legs on levelling feet, top and bottom rails and corner gussets
(``fixtures.tslot``).
Deck, legs and rails collide as plain boxes (an arm can hit them); the slots, end bores,
gussets and feet are visual only.

The default export ships in ``assets/fixtures/robot_table``; other sizes are generated
once in the DeployBench cache.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deploybench.assets.geometry import tslot
from deploybench.assets.library import resolve_model
from deploybench.assets.materials import surfaces

DESIGN = "tslot-2"  # part of the asset parameters, so that cached older designs are rebuilt
LEG = tslot.MODULE  # m, 4040 profile
DECK_PROFILE = 0.120  # m, nominal width of one deck profile (40 x 120 laid flat)
DECK_SLOTS = 2  # slots along each wide face of a deck profile (chosen for looks)
JOINT = 0.004  # m, dark joint drawn between neighbouring deck profiles, so that each one reads
LOW_RAIL_Z = 0.16  # m, centre of the bottom rails above the floor
FOOT_HEIGHT = 0.045  # m, levelling foot under each leg
GUSSET = 0.038  # m, leg of the triangular corner bracket
DARK = "0.10 0.10 0.11 1"  # bores and foot pads
CAST = "0.62 0.64 0.66 1"  # cast aluminium gussets and feet
SCREW = "0.30 0.31 0.33 1"


def table_parameters(width: float, depth: float, height: float, top_thickness: float, front: float) -> dict:
    """Parameters of one station variant (station frame: width along y, depth along x)."""
    sizes = {"width": width, "depth": depth, "height": height, "top_thickness": top_thickness}
    return {**sizes, "front": front, "design": DESIGN}


_ALONG = tslot.ALONG


def table_mjcf(
    asset_dir: Path,
    width: float,
    depth: float,
    height: float,
    top_thickness: float,
    front: float | None = None,
    name: str = "robot_table",
    design: str = DESIGN,
) -> Path:
    """Station MJCF: the top surface at z = 0, the frame down to the floor at z = -height."""
    if design != DESIGN:
        raise ValueError(f"unknown station design {design!r}")
    if min(width, depth, top_thickness) <= 0 or height <= top_thickness:
        raise ValueError("station dimensions must be positive and the deck thinner than the station is high")
    if min(width, depth) < 4 * LEG or top_thickness < tslot.MODULE - 1e-9:
        raise ValueError("station too small for 40 mm profiles")
    if height < top_thickness + LOW_RAIL_Z + 3 * LEG:
        raise ValueError("station too low for its frame")
    asset_dir.mkdir(parents=True, exist_ok=True)

    t = top_thickness
    cx = 0.0 if front is None else front - depth / 2  # x of the middle of the deck
    lx, ly = depth / 2 - LEG / 2, width / 2 - LEG / 2
    meshes: dict[str, str] = {}
    geoms: list[str] = []

    def mesh(key: str, polygon: np.ndarray, length: float) -> str:
        if key not in meshes:
            tslot.write_prism(asset_dir / f"{key}.obj", polygon, length)
            meshes[key] = f'<mesh name="{key}" file="{key}.obj"/>'
        return key

    def visual(attributes: str) -> None:
        geoms.append(f'<geom {attributes} contype="0" conaffinity="0" group="1" density="0"/>')

    def beam(gname: str, axis: str, length: float, across: tuple[float, float], pos: tuple[float, float, float]):
        """A profile along ``axis`` with cross-section ``across`` (prism x, y): box collision, mesh look."""
        sx, sy = across
        geoms.extend(
            tslot.beam(
                gname, axis, length, across, pos, mesh=mesh,
                mesh_key=f"profile_{round(sx * 1000)}x{round(sy * 1000)}_{round(length * 1000)}", material="aluminium",
            )
        )  # fmt: skip

    # deck: flat profiles along y. One collision box, so the mounting surface is flat and continuous.
    count = max(1, round(depth / DECK_PROFILE))
    each = depth / count
    geoms.append(
        f'<geom name="top" type="box" size="{depth / 2:.4f} {width / 2:.4f} {t / 2:.4f}" '
        f'pos="{cx:.4f} 0 {-t / 2:.4f}" group="3" rgba="0.5 0.5 0.5 1"/>'
    )
    plank = each - JOINT  # visible width of one profile
    deck_key = mesh(f"deck_{round(plank * 1000)}x{round(t * 1000)}", tslot.outline(plank, t, DECK_SLOTS), width)
    for i in range(1, count):
        visual(
            f'name="joint{i}" type="box" size="{JOINT / 2 + 0.0015:.4f} {width / 2 - 0.0005:.4f} 0.0015" '
            f'pos="{cx - depth / 2 + each * i:.4f} 0 -0.0030" rgba="{DARK}"'
        )
    for i in range(count):
        x = cx - depth / 2 + each * (i + 0.5)
        visual(
            f'name="deck{i}_vis" type="mesh" mesh="{deck_key}" pos="{x:.4f} 0 {-t / 2:.4f}" '
            f'quat="{_ALONG["y"]}" material="aluminium"'
        )
        for j, (u, _) in enumerate(tslot.bores(plank, t, DECK_SLOTS)):  # centre holes on the two cut ends
            for end, sign in (("a", 1), ("b", -1)):
                visual(
                    f'name="bore{i}_{j}{end}" type="cylinder" size="{tslot.BORE_RADIUS} 0.0004" '
                    f'pos="{x + u:.4f} {sign * width / 2:.4f} {-t / 2:.4f}" quat="{_ALONG["y"]}" rgba="{DARK}"'
                )

    # legs, from under the deck to the floor: the lowest part is the levelling foot
    leg_h = height - t
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        x, y = cx + sx * lx, sy * ly
        geoms.append(
            f'<geom name="leg{i}" type="box" size="{LEG / 2:.4f} {LEG / 2:.4f} {leg_h / 2:.4f}" '
            f'pos="{x:.4f} {y:.4f} {-t - leg_h / 2:.4f}" group="3" rgba="0.5 0.5 0.5 1"/>'
        )
        profile_h = leg_h - FOOT_HEIGHT
        key = mesh(f"leg_{round(profile_h * 1000)}", tslot.outline(LEG, LEG), profile_h)
        visual(
            f'name="leg{i}_vis" type="mesh" mesh="{key}" pos="{x:.4f} {y:.4f} {-t - profile_h / 2:.4f}" '
            'material="aluminium"'
        )
        for part, radius, half, z, colour in (
            ("plate", 0.0185, 0.004, -t - profile_h - 0.004, CAST),
            ("stem", 0.0070, 0.015, -height + 0.027, SCREW),
            ("pad", 0.0300, 0.007, -height + 0.007, DARK),
        ):
            visual(
                f'name="foot{i}_{part}" type="cylinder" size="{radius} {half}" pos="{x:.4f} {y:.4f} {z:.4f}" '
                f'rgba="{colour}"'
            )

    # rails between the legs, under the deck and near the floor
    along_x, along_y = depth - 2 * LEG, width - 2 * LEG
    top_z, low_z = -t - LEG / 2, -height + LOW_RAIL_Z
    for level, z in (("top", top_z), ("low", low_z)):
        for i, sy in enumerate((1, -1)):
            beam(f"rail_{level}_side{i}", "x", along_x, (LEG, LEG), (cx, sy * ly, z))
        for i, sx in enumerate((1, -1)):
            if level == "low" and sx > 0:
                continue  # the machine side stays open for hoses and cleaning
            beam(f"rail_{level}_long{i}", "y", along_y, (LEG, LEG), (cx + sx * lx, 0.0, z))

    # triangular gussets where the rails meet the legs, with the head of one screw on each leg of the angle
    corner = np.array([[0.0, 0.0], [GUSSET, 0.0], [GUSSET, 0.006], [0.006, GUSSET], [0.0, GUSSET]])
    gusset_key = mesh("gusset", corner, 0.030)
    # (position of the inner corner, directions of the two legs of the angle)
    joints = []
    for sx in (1, -1):
        for sy in (1, -1):
            under_top = top_z - LEG / 2
            over_low = low_z + LEG / 2
            for z, up in ((under_top, -1), (over_low, 1)):
                joints.append(((cx + sx * (lx - LEG / 2), sy * ly, z), (-sx, 0, 0), (0, 0, up)))
            joints.append(((cx + sx * lx, sy * (ly - LEG / 2), under_top), (0, -sy, 0), (0, 0, -1)))
    for i, (at, a, b) in enumerate(joints):
        a, b = np.array(a, float), np.array(b, float)
        third = np.cross(a, b)
        quat = _quat(np.stack([a, b, third], axis=1))
        visual(
            f'name="gusset{i}" type="mesh" mesh="{gusset_key}" pos="{at[0]:.4f} {at[1]:.4f} {at[2]:.4f}" '
            f'quat="{quat}" rgba="{CAST}"'
        )

    # anodised aluminium: fine extrusion lines (artistic appearance)
    surfaces.save_map(asset_dir / "tex_aluminium.png", surfaces.brushed(31, 512, (0.70, 0.71, 0.72), 0.025, 0.04))
    newline = "\n"
    xml = f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <default><geom density="2700" friction="0.8 0.005 0.0001"/></default>
  <asset>
    <texture name="t_aluminium" type="cube" file="tex_aluminium.png"/>
    <material name="aluminium" texture="t_aluminium" specular="0.6" shininess="0.5"/>
{newline.join("    " + m for m in meshes.values())}
  </asset>
  <worldbody>
    <body name="table">
{newline.join("      " + g for g in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def _quat(matrix: np.ndarray) -> str:
    """wxyz of a proper rotation matrix, as MJCF text."""
    m = matrix
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    # take the largest component as positive and the signs of the others from the off-diagonals
    q = np.array([w, x, y, z])
    k = int(np.argmax(q))
    pairs = {
        (0, 1): m[2, 1] - m[1, 2], (0, 2): m[0, 2] - m[2, 0], (0, 3): m[1, 0] - m[0, 1],
        (1, 2): m[0, 1] + m[1, 0], (1, 3): m[0, 2] + m[2, 0], (2, 3): m[1, 2] + m[2, 1],
    }  # fmt: skip
    for other in range(4):
        if other != k and pairs[tuple(sorted((k, other)))] < 0:
            q[other] = -q[other]
    return " ".join(f"{v:.7f}" for v in q / np.linalg.norm(q))


def build_table_asset(parameters: dict, directory: Path) -> None:
    """Export the fixture as ``model.xml``, loadable directly by MuJoCo."""
    table_mjcf(directory, **parameters).rename(directory / "model.xml")


def table_asset(
    width: float,
    depth: float,
    height: float,
    top_thickness: float,
    front: float,
    *,
    model_dir: str = "fixtures/robot_table/v0",
) -> Path:
    parameters = table_parameters(width, depth, height, top_thickness, front)
    return resolve_model(model_dir, parameters, lambda d: build_table_asset(parameters, d))
