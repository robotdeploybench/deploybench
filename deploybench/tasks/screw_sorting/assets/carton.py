"""Open cardboard box holding the unsorted fasteners of the screw-sorting task, drawn by code.

Box frame (metres): origin at the centre of the footprint on the bench top, +x towards the bin (away
from the operator, i.e. from the robot), +y to the left of the operator, +z up. The wall on the
operator's side (-x) is cut low (an access notch, as the operator reaches over it); the other
three walls are full height. Dimensions are estimates (``tasks/screw_sorting/params.py``).

Collision: a thick floor slab (its top 4 mm above the bench: the cardboard floor; the slab is thick
so small parts cannot tunnel) and four wall boxes. They are not drawn: what is seen are visual meshes
on the same faces (no contact, no mass), as in the source's head-camera frames: an open kraft box with
its flaps gone, worn and torn top edges (a few notches up to a few millimetres, never above the
collision walls), a darker inside that shades towards the floor and the corners, and a dark floor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.screw_sorting.assets import sorting_shapes as shapes
from deploybench.tasks.screw_sorting.assets import sorting_surfaces as tex

DESIGN = "carton-6"
_LOOK = 'contype="0" conaffinity="0" density="0"'
CORNER_R = 0.003  # m: radius of the box's folded outer corners (inside the collision corner)
FLUTE_TILE = 0.013  # m of cut edge per repeat of the fluting image (two flutes)
_UV_SPAN = (0.288, 0.090)  # m of wall per repeat of the outer kraft image (columns, rows)


@dataclass(frozen=True)
class CartonGeom:
    """Geometry of the box (m). Provenance of each value: ``tasks/screw_sorting/params.py``."""

    inner_x: float = 0.200  # towards the bin (assumed; hand-dwell spread 0.11 x 0.15 m)
    inner_y: float = 0.220
    height: float = 0.085  # three full-height walls (assumed)
    notch_height: float = 0.045  # the wall on the operator's side (decision: access)
    wall: float = 0.004
    floor_h: float = 0.004  # top of the cardboard floor above the bench

    @property
    def outer_x(self) -> float:
        return self.inner_x + 2 * self.wall

    @property
    def outer_y(self) -> float:
        return self.inner_y + 2 * self.wall


def carton_parameters(g: CartonGeom) -> dict:
    return {**asdict(g), "design": DESIGN}


def _wear(rng: np.random.Generator, length: float, n: int) -> np.ndarray:
    """How far (m) the worn top edge lies below the wall's top at ``n`` stations along a wall: a fraction of
    a millimetre of rounding, and two or three torn notches; none within 12 mm of the corners."""
    s = np.linspace(0.0, length, n)
    drop = 0.0003 + 0.0004 * (1 + surfaces.noise(rng, (1, n), (1, max(2, n // 6)))[0])
    for _ in range(int(rng.integers(2, 4))):
        centre, half, deep = rng.uniform(0.03, length - 0.03), rng.uniform(0.003, 0.009), rng.uniform(0.002, 0.006)
        shape = np.clip(1 - np.abs(s - centre) / half, 0, 1) ** rng.uniform(0.6, 1.4)
        drop = np.maximum(drop, deep * shape * (0.8 + 0.2 * rng.random(n)))
    return np.where((s < 0.012) | (s > length - 0.012), 0.0, drop)


def _wall_meshes(
    asset_dir: Path,
    stem: str,
    rng: np.random.Generator,
    length: float,
    height: float,
    t: float,
    u0: float,
    round_ends: bool,
) -> None:
    """OBJs of one wall in its own frame: s along the wall (0..length), the outer face at y = -t/2, the inner at
    y = +t/2, z up. Outer face (planar kraft map, its top row at the wall's top), inner face (u across the wall,
    v up to 85 mm) and the worn top, which shows the board's fluting. With ``round_ends`` the outer face turns
    round both ends of the wall with radius ``CORNER_R`` and closes them: the folded corners of the box, inside
    the collision wall's square corner."""
    n = max(8, int(length / 0.003) + 1)
    stations = np.linspace(0.0, length, n)
    worn = height - _wear(rng, length, n)
    r = CORNER_R if round_ends else 0.0
    s = np.linspace(r, length - r, n)  # the straight run
    y_out = np.full(n, -t / 2)
    if round_ends:
        arc = np.radians(np.linspace(90.0, 0.0, 5)[:-1])
        lead_s, lead_y = r - r * np.sin(arc), -t / 2 + r - r * np.cos(arc)
        s = np.concatenate([lead_s, s, length - lead_s[::-1]])
        y_out = np.concatenate([lead_y, y_out, lead_y[::-1]])
    top = np.interp(s, stations, worn)
    m = len(s)
    run = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s), np.diff(y_out)))])  # length along the outer face

    def column(points_s, points_y, z) -> np.ndarray:
        return np.stack([points_s, points_y, z], axis=1)

    outer = shapes.UvMesh()
    so, yo, zo, ro = s, y_out, top, run
    if round_ends:  # the two ends of the wall, from the inner face round to the outer one
        so = np.concatenate([[0.0], s, [length]])
        yo = np.concatenate([[t / 2], y_out, [t / 2]])
        zo = np.concatenate([[top[0]], top, [top[-1]]])
        ro = np.concatenate([[-(t - r)], run, [run[-1] + t - r]])
    outer.grid(
        np.stack([column(so, yo, np.zeros(len(so))), column(so, yo, zo)]),
        np.stack(
            [
                np.stack([(ro + u0) / _UV_SPAN[0], np.full(len(so), height / _UV_SPAN[1])], axis=1),
                np.stack([(ro + u0) / _UV_SPAN[0], (height - zo) / _UV_SPAN[1]], axis=1),
            ]
        ),
    )
    outer.write(asset_dir / f"{stem}_out.obj")
    inner = shapes.UvMesh()
    y_in = np.full(m, t / 2)
    inner.grid(
        np.stack([column(s, y_in, np.zeros(m)), column(s, y_in, top)]),
        np.stack([np.stack([s / length, np.ones(m)], axis=1), np.stack([s / length, 1.0 - top / 0.085], axis=1)]),
        flip=True,
    )
    inner.write(asset_dir / f"{stem}_in.obj")
    edge = shapes.UvMesh()
    edge.grid(
        np.stack([column(s, y_out, top), column(s, y_in, top)]),
        np.stack([np.stack([s / FLUTE_TILE, np.zeros(m)], axis=1), np.stack([s / FLUTE_TILE, np.ones(m)], axis=1)]),
    )
    edge.write(asset_dir / f"{stem}_top.obj")


def carton_mjcf(asset_dir: Path, g: CartonGeom, name: str = "carton") -> Path:
    asset_dir.mkdir(parents=True, exist_ok=True)
    surfaces.save_map(asset_dir / "tex_kraft.png", tex.kraft(31))
    surfaces.save_map(asset_dir / "tex_inside.png", tex.kraft_inside(32))
    surfaces.save_map(asset_dir / "tex_floor.png", tex.carton_floor(33))
    surfaces.save_map(asset_dir / "tex_edge.png", tex.board_edge())
    geoms = []
    hidden = 'group="3" rgba="0.6 0.5 0.35 1"'

    def box(gname: str, half, pos, extra: str) -> None:
        h3 = " ".join(f"{v:.5f}" for v in half)
        p3 = " ".join(f"{v:.5f}" for v in pos)
        geoms.append(f'<geom name="{gname}" type="box" size="{h3}" pos="{p3}" {hidden} {extra}/>')

    slab = 0.020
    box(
        "floor",
        (g.outer_x / 2, g.outer_y / 2, slab / 2),
        (0.0, 0.0, g.floor_h - slab / 2),
        'friction="0.8 0.005 0.0001"',
    )
    hx, hy, t = g.inner_x / 2, g.inner_y / 2, g.wall
    for gname, hgt, centre, half in (
        ("wall_near", g.notch_height, (-hx - t / 2, 0.0), (t / 2, g.outer_y / 2)),
        ("wall_far", g.height, (hx + t / 2, 0.0), (t / 2, g.outer_y / 2)),
        ("wall_left", g.height, (0.0, hy + t / 2), (g.outer_x / 2, t / 2)),
        ("wall_right", g.height, (0.0, -hy - t / 2), (g.outer_x / 2, t / 2)),
    ):
        box(gname, (half[0], half[1], hgt / 2), (centre[0], centre[1], hgt / 2), 'friction="0.6 0.005 0.0001"')
    # looks: the floor inside, and each wall as an outer face, an inner face and a worn top
    quad = [
        f"v {-hx:.4f} {-hy:.4f} 0", f"v {hx:.4f} {-hy:.4f} 0", f"v {hx:.4f} {hy:.4f} 0", f"v {-hx:.4f} {hy:.4f} 0",
        "vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "f 1/1 2/2 3/3", "f 1/1 3/3 4/4",
    ]  # fmt: skip
    (asset_dir / "floor.obj").write_text("\n".join(quad) + "\n")
    meshes = ['<mesh name="floor_quad" file="floor.obj" inertia="shell"/>']
    geoms.append(
        f'<geom name="floor_vis" type="mesh" mesh="floor_quad" pos="0 0 {g.floor_h:.4f}" material="floor" {_LOOK}/>'
    )
    rng = np.random.default_rng(34)
    # (stem, length, height, origin of s = 0, yaw of +s in degrees); the wall frame's -y face is the outside.
    # Near and far walls run between the side walls; the side walls run the full outer length, and their ends
    # (the top mesh closes them) show at the corners.
    walls = (
        ("near", g.inner_y, g.notch_height, (-hx - t / 2, hy), -90.0, False),
        ("far", g.inner_y, g.height, (hx + t / 2, -hy), 90.0, False),
        ("left", g.outer_x, g.height, (hx + t, hy + t / 2), 180.0, True),
        ("right", g.outer_x, g.height, (-hx - t, -hy - t / 2), 0.0, True),
    )
    for k, (stem, length, height, (ox, oy), yaw, round_ends) in enumerate(walls):
        _wall_meshes(asset_dir, stem, rng, length, height, t, 0.02 * k, round_ends)
        for part, material in (("out", "kraft"), ("in", "inside"), ("top", "cut_edge")):
            meshes.append(f'<mesh name="{stem}_{part}" file="{stem}_{part}.obj" inertia="shell"/>')
            geoms.append(
                f'<geom name="{stem}_{part}" type="mesh" mesh="{stem}_{part}" pos="{ox:.5f} {oy:.5f} 0" '
                f'euler="0 0 {yaw:.1f}" material="{material}" {_LOOK}/>'
            )
    newline = "\n"
    xml = f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <default><geom density="100" friction="0.6 0.005 0.0001"/></default>
  <asset>
    <texture name="t_kraft" type="2d" file="tex_kraft.png"/>
    <material name="kraft" texture="t_kraft" specular="0.04" shininess="0.05"/>
    <texture name="t_inside" type="2d" file="tex_inside.png"/>
    <material name="inside" texture="t_inside" specular="0.03" shininess="0.05"/>
    <texture name="t_floor" type="2d" file="tex_floor.png"/>
    <material name="floor" texture="t_floor" specular="0.03" shininess="0.03"/>
    <texture name="t_edge" type="2d" file="tex_edge.png"/>
    <material name="cut_edge" texture="t_edge" specular="0.04" shininess="0.05"/>
{newline.join("    " + m for m in meshes)}
  </asset>
  <worldbody>
    <body name="carton">
{newline.join("      " + x for x in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_carton_asset(g: CartonGeom, directory: Path) -> None:
    carton_mjcf(directory, g).rename(directory / "model.xml")


def carton_asset(g: CartonGeom, *, model_dir: str = "fixtures/carton/v0") -> Path:
    parameters = carton_parameters(g)
    return resolve_model(model_dir, parameters, lambda d: build_carton_asset(g, d))
