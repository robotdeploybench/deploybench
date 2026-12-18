"""Packing bench of ``BoxPacking-v0``: a mat-topped, blue steel bench beside the robot station.

Frame: the station frame (origin on the robot station's top surface, ``+x`` towards the bench,
``+z`` up, the floor at ``-height``). The bench top is flush with the station top (z = 0), starts
``front`` metres from the origin, is ``depth`` deep along x and ``width`` wide along y (centred).
The top, four legs, the rails and the aprons collide as boxes. The boxes of the frame are hidden (geom
group 3); what is seen of it is a drawn layer on the same places (visual only): square steel tube with rounded
corners, each leg on a levelling foot (a threaded stud and a black pad), and a bolt head where each rail and apron
meets a leg. No drawn point is more than 5 mm from a box that collides (``tests/unit/test_box_packing_look.py``).
The rounded edges of the top and the clutter around the bench (``packing_props``) are visual only too. Also draws
the floor texture of the packing hall (blue epoxy with yellow lane lines, tyre marks and stains).

Appearance is artistic, not measured: a dark teal rubber mat, well worn (chalky scuffs wiped along the
bench, scratches, specks of glue, old tape and its residue), rounded edges all round (as the bench in the
clips), a contact shadow under the carton and the supplies, a blue painted steel frame, a painted floor,
all drawn by code from fixed seeds. ``zones`` (carton and supply footprints in the station frame) only tell
the painter where to put shadows and tape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.box_packing.assets import packing_mesh as pm
from deploybench.tasks.box_packing.assets import packing_props as props
from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "bench-6"
LEG = 0.050  # m, square steel tube
RAIL = 0.040
APRON_H = 0.070  # m, height of the aprons under the top
LOW_RAIL_Z = 0.25  # m above the floor
TUBE_R = 0.005  # m, corner radius of the drawn tube
FOOT_H = 0.035  # m, the drawn leg ends this far above the floor, on its levelling foot
FOOT_R = 0.028  # m, radius of the foot's pad
FRAME_TILE = 0.25  # m of tube per repeat of the paint texture
HIDDEN = 'rgba="0.09 0.27 0.66 1" group="3"'  # the frame's collision boxes: not drawn, the tube meshes are
TOP_PX = 1536


def bench_parameters(
    front: float, depth: float, width: float, thickness: float, height: float, zones: dict | None = None
) -> dict:
    return {
        "front": front,
        "depth": depth,
        "width": width,
        "thickness": thickness,
        "height": height,
        "zones": zones or {},
        "design": DESIGN,
    }


def _top(front: float, depth: float, width: float, zones: dict) -> np.ndarray:
    """Top map: columns along x (front..front + depth), rows along y (+y at the top)."""
    rng = np.random.default_rng(71)
    uu, vv = paint.plane_coords(TOP_PX, (front, front + depth), (-width / 2, width / 2))
    img = paint.worn_mat(71, TOP_PX, base=(0.054, 0.237, 0.199))
    # the near edge, where forearms and boxes rub, is scuffed lighter than the rest
    near = np.exp(-np.clip(uu - front, 0, None) / 0.09)
    rub = paint.smooth(0.0, 0.9, paint.noise(rng, uu.shape, (24, 90)) + 0.5 * paint.noise(rng, uu.shape, (60, 200)))
    img = paint.mix(img, (0.52, 0.60, 0.58), 0.36 * near * rub)
    c, s = zones.get("carton"), zones.get("supply")
    if s:
        sx, sy, dx, dy = s
        for sign in (1.0, -1.0):
            rect = (sx - dx / 2, sign * sy - dy / 2, sx + dx / 2, sign * sy + dy / 2)
            img = paint.rect_shadow(img, uu, vv, rect, 0.012, 0.42)
            # what is left of an old tape marking: a yellow strip along the outer side, torn short
            v_out = sign * (sy + dy / 2 + 0.035)
            strip = (rect[0] + 0.02, min(v_out, v_out + sign * 0.016), rect[2] - 0.05, max(v_out, v_out + sign * 0.016))
            img = paint.tape_strip(img, uu, vv, strip, (0.92, 0.78, 0.14), rng)
    if c:
        cx, cy, ox, oy = c
        rect = (cx - ox / 2, cy - oy / 2, cx + ox / 2, cy + oy / 2)
        img = paint.rect_shadow(img, uu, vv, rect, 0.035, 0.55)
    # residue of clear tape (dusty rectangles) where sheets and labels were taped down
    for _ in range(9):
        u0 = rng.uniform(front + 0.02, front + depth - 0.08)
        v0 = rng.uniform(-width / 2 + 0.03, width / 2 - 0.10)
        long = rng.uniform(0.04, 0.09)
        dims = (long, 0.024) if rng.random() < 0.5 else (0.024, long)
        img = paint.tape_strip(img, uu, vv, (u0, v0, u0 + dims[0], v0 + dims[1]), (0.40, 0.50, 0.46), rng, 0.45)
    # the far edge collects dirt
    far = np.exp(-np.clip(front + depth - uu, 0, None) / 0.03)
    img *= (1 - 0.18 * far)[..., None]
    return np.clip(img, 0, 1)


def _frame_paint(seed: int, size: int) -> np.ndarray:
    """Blue painted steel: slight orange peel, scuffs to bare grey metal and scratches."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * (0.09, 0.27, 0.66)
    img *= (1 + 0.05 * paint.noise(rng, s, (8, 8)) + 0.03 * paint.noise(rng, s, (60, 60)))[..., None]
    img = paint.mix(img, (0.42, 0.44, 0.46), 0.6 * paint.smooth(0.75, 1.0, paint.noise(rng, s, (12, 12))))
    return np.clip(surfaces.scratches(rng, img, size // 4, 0.08), 0, 1)


def _floor(seed: int, size: int) -> np.ndarray:
    """Bright blue epoxy floor tile: speckle, light scuffs, oil stains, tyre marks, and along two edges a
    yellow lane line with a dark joint beside it."""
    rng = np.random.default_rng(seed)
    n = surfaces.noise
    s = (size, size)
    img = np.ones((size, size, 3)) * (0.12, 0.265, 0.45)  # less saturated than before: sealed concrete under epoxy
    img *= (1 + 0.07 * n(rng, s, (6, 6)) + 0.03 * n(rng, s, (90, 90)))[..., None]
    img *= (1 + 0.04 * rng.normal(0.0, 1.0, s) + 0.04 * n(rng, s, (size // 4, size // 4)))[
        ..., None
    ]  # aggregate speckle
    img = paint.mix(img, (0.62, 0.66, 0.72), 0.5 * paint.smooth(0.93, 1.0, n(rng, s, (size // 2, size // 2))))  # flecks
    # trowel / roller sheen: broad soft light and dark bands
    img *= (1 + 0.06 * n(rng, s, (3, 3)) + 0.03 * n(rng, s, (2, 12)))[..., None]
    img = paint.mix(
        img, (0.32, 0.38, 0.48), 0.10 * paint.smooth(0.55, 0.9, n(rng, s, (14, 14)) + 0.5 * n(rng, s, (50, 50)))
    )
    img = paint.mix(img, (0.03, 0.10, 0.26), 0.18 * paint.smooth(0.65, 1.0, n(rng, s, (5, 5))))  # oil stains
    joint = max(3, size // 160)
    img[size // 40 + 8 : size // 40 + 8 + joint] *= 0.25  # the dark joint beside each lane line
    img[:, size // 40 + 8 : size // 40 + 8 + joint] *= 0.25
    for _ in range(14):  # rubber and pallet-truck marks
        x0, y0 = rng.uniform(0, size), rng.uniform(0, size)
        a = rng.uniform(0, np.pi)
        t = np.arange(int(rng.uniform(0.15, 0.5) * size))
        xs, ys = (x0 + t * np.cos(a)).astype(int) % size, (y0 + t * np.sin(a)).astype(int) % size
        for off in (0, 7):
            img[(ys + off) % size, xs] *= 0.78
    line = max(6, size // 40)
    for axis in (0, 1):  # lane lines on the first rows and columns of the tile
        sl = [slice(None), slice(None)]
        sl[axis] = slice(0, line)
        region = img[tuple(sl)]
        wear = 1 - 0.45 * paint.smooth(
            0.3, 0.9, n(rng, region.shape[:2], (3, 20)) + 0.5 * n(rng, region.shape[:2], (8, 70))
        )
        img[tuple(sl)] = np.array((0.78, 0.64, 0.16)) * wear[..., None]
    return np.clip(surfaces.scratches(rng, img, size // 3, 0.05), 0, 1)


def frame_look(d: pm.Drawn, cx: float, lx: float, ly: float, thickness: float, height: float) -> None:
    """The drawn steel frame on the places of its collision boxes: rounded square tube, levelling feet, bolt heads."""
    uv = pm.tile_uv(FRAME_TILE)
    leg_h = height - thickness
    low_z = -height + LOW_RAIL_Z
    leg = pm.Solid().add(pm.rounded_box((LEG, LEG, leg_h - FOOT_H), TUBE_R), (0, 0, FOOT_H / 2), uv=uv)
    foot = pm.Solid()
    foot.add(pm.cylinder(0.008, FOOT_H, 16), (0, 0, -leg_h / 2 + FOOT_H / 2))  # threaded stud
    foot.add(pm.cylinder(0.014, 0.008, 6, 0.001), (0, 0, -leg_h / 2 + FOOT_H - 0.006))  # lock nut
    foot.add(pm.cylinder(FOOT_R, 0.012, 28, 0.003), (0, 0, -leg_h / 2 + 0.006))  # pad
    side = pm.Solid().add(pm.rounded_box((lx * 2 - LEG, RAIL, RAIL), TUBE_R - 0.001), uv=uv)
    cross = pm.Solid().add(pm.rounded_box((RAIL, ly * 2 - LEG, RAIL), TUBE_R - 0.001), uv=uv)
    apron = pm.Solid().add(pm.rounded_box((RAIL, ly * 2 - LEG, APRON_H), TUBE_R - 0.001), uv=uv)
    for key, solid in (("leg", leg), ("foot", foot), ("rail_side", side), ("rail_cross", cross), ("apron", apron)):
        d.mesh(f"frame_{key}", solid)
    head = pm.cylinder(0.006, 0.004, 6, 0.001)  # hexagon heads, 2 mm of them inside the tube
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        x, y = cx + sx * lx, sy * ly
        z = -thickness - leg_h / 2
        d.geom(f"leg{i}_look", "frame_leg", "frame", (x, y, z))
        d.geom(f"leg{i}_foot", "frame_foot", "foot", (x, y, z))
        bolts = pm.Solid()
        bolts.add(head, (x + sx * LEG / 2, y, low_z + 0.008), "x")  # holds the side rail
        bolts.add(head, (x, y + sy * LEG / 2, low_z - 0.008), "y")  # holds the cross rail
        bolts.add(head, (x, y + sy * LEG / 2, -thickness - APRON_H / 2), "y")  # holds the apron
        d.part(f"leg{i}_bolts", bolts, "zinc")
    for i, sy in enumerate((1, -1)):
        d.geom(f"rail_side{i}_look", "frame_rail_side", "frame", (cx, sy * ly, low_z))
    for i, sx in enumerate((1, -1)):
        d.geom(f"rail_cross{i}_look", "frame_rail_cross", "frame", (cx + sx * lx, 0, low_z))
        d.geom(f"apron{i}_look", "frame_apron", "frame", (cx + sx * lx, 0, -thickness - APRON_H / 2))


def bench_mjcf(
    asset_dir: Path,
    front: float,
    depth: float,
    width: float,
    thickness: float,
    height: float,
    zones: dict | None = None,
    name: str = "packing_bench",
    design: str = DESIGN,
) -> Path:
    if design != DESIGN:
        raise ValueError(f"unknown bench design {design!r}")
    if min(front, depth, width, thickness) <= 0 or height <= thickness + LOW_RAIL_Z + RAIL:
        raise ValueError("bench dimensions must be positive and the bench high enough for its frame")
    asset_dir.mkdir(parents=True, exist_ok=True)
    surfaces.save_map(asset_dir / "tex_top.png", _top(front, depth, width, zones or {}))
    edge = np.ones((TOP_PX, TOP_PX, 3)) * (0.035, 0.17, 0.165)  # a cube texture's faces share one size
    for key in ("back", "right", "left", "up", "down"):
        surfaces.save_map(asset_dir / f"tex_edge_{key}.png", edge)
    surfaces.save_map(asset_dir / "tex_frame.png", _frame_paint(72, 256))
    surfaces.save_map(asset_dir / "tex_floor.png", _floor(73, 1024))
    cx = front + depth / 2
    geoms = [
        f'<geom name="top" type="box" size="{depth / 2:.4f} {width / 2:.4f} {thickness / 2:.4f}" '
        f'pos="{cx:.4f} 0 {-thickness / 2:.4f}" material="laminate" friction="0.6 0.005 0.0001"/>'
    ]
    # rounded edges all round (visual only): half of a capsule on each edge, flush with the top
    r, x0, x1, hw = thickness / 2, front, front + depth, width / 2
    for name, a, b in (
        ("round_near", (x0, -hw), (x0, hw)),
        ("round_far", (x1, -hw), (x1, hw)),
        ("round_left", (x0, hw), (x1, hw)),
        ("round_right", (x0, -hw), (x1, -hw)),
    ):
        geoms.append(
            f'<geom name="{name}" type="capsule" size="{r:.4f}" fromto="{a[0]:.4f} {a[1]:.4f} {-r:.4f} '
            f'{b[0]:.4f} {b[1]:.4f} {-r:.4f}" material="mat_edge" contype="0" conaffinity="0" density="0" group="1"/>'
        )
    lx, ly = depth / 2 - LEG / 2 - 0.02, width / 2 - LEG / 2 - 0.02
    leg_h = height - thickness
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        geoms.append(
            f'<geom name="leg{i}" type="box" size="{LEG / 2:.4f} {LEG / 2:.4f} {leg_h / 2:.4f}" '
            f'pos="{cx + sx * lx:.4f} {sy * ly:.4f} {-thickness - leg_h / 2:.4f}" {HIDDEN}/>'
        )
    low_z = -height + LOW_RAIL_Z
    for i, sy in enumerate((1, -1)):  # side rails along x
        geoms.append(
            f'<geom name="rail_side{i}" type="box" size="{(lx * 2 - LEG) / 2:.4f} {RAIL / 2:.4f} {RAIL / 2:.4f}" '
            f'pos="{cx:.4f} {sy * ly:.4f} {low_z:.4f}" {HIDDEN}/>'
        )
    for i, sx in enumerate((1, -1)):  # cross rails along y
        geoms.append(
            f'<geom name="rail_cross{i}" type="box" size="{RAIL / 2:.4f} {(ly * 2 - LEG) / 2:.4f} {RAIL / 2:.4f}" '
            f'pos="{cx + sx * lx:.4f} 0 {low_z:.4f}" {HIDDEN}/>'
        )
    for i, sx in enumerate((1, -1)):  # apron under the top, along y: gives the top its thick edge
        geoms.append(
            f'<geom name="apron{i}" type="box" size="{RAIL / 2:.4f} {(ly * 2 - LEG) / 2:.4f} {APRON_H / 2:.4f}" '
            f'pos="{cx + sx * lx:.4f} 0 {-thickness - APRON_H / 2:.4f}" {HIDDEN}/>'
        )
    d = pm.Drawn(asset_dir)
    frame_look(d, cx, lx, ly, thickness, height)
    props.props(d, front, depth, width, height)  # the clutter around the bench, visual only
    geoms += d.geoms
    assets = props.props_assets(asset_dir) + d.assets
    newline = "\n"
    xml = f"""<mujoco model="{name}">
  <compiler texturedir="." meshdir="."/>
  <default><geom density="1500" friction="0.6 0.005 0.0001"/></default>
  <asset>
    <texture name="t_laminate" type="cube" filefront="tex_top.png" fileback="tex_edge_back.png"
             fileright="tex_edge_right.png" fileleft="tex_edge_left.png" fileup="tex_edge_up.png"
             filedown="tex_edge_down.png"/>
    <texture name="t_frame" type="2d" file="tex_frame.png"/>
    <material name="laminate" texture="t_laminate" specular="0.40" shininess="0.45"/>
    <material name="mat_edge" rgba="0.045 0.20 0.195 1" specular="0.45" shininess="0.5"/>
    <material name="frame" texture="t_frame" specular="0.45" shininess="0.45"/>
    <material name="foot" rgba="0.06 0.06 0.07 1" specular="0.3" shininess="0.3"/>
    <material name="zinc" rgba="0.74 0.75 0.76 1" specular="0.8" shininess="0.7"/>
{newline.join("    " + a for a in assets)}
  </asset>
  <worldbody>
    <body name="bench">
{newline.join("      " + g for g in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_bench_asset(parameters: dict, directory: Path) -> None:
    bench_mjcf(directory, **parameters).rename(directory / "model.xml")


def bench_asset(
    front: float,
    depth: float,
    width: float,
    thickness: float,
    height: float,
    zones: dict | None = None,
    *,
    model_dir: str = "fixtures/packing_bench/v0",
) -> Path:
    parameters = bench_parameters(front, depth, width, thickness, height, zones)
    return resolve_model(model_dir, parameters, lambda d: build_bench_asset(parameters, d))
