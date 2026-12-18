"""Wooden bench top of the screw-sorting task, drawn by code.

Bench frame (metres): origin at the centre of the top surface, +x away from the operator (the robot
station's front edge abuts the bench's near edge), +y across, +z up. The top is one collision box;
the frame (legs, aprons, drawers, stretchers, levelling feet) is visual, as it always was: it is only seen
from the overview camera and no part of the task reaches it. The drawn top lies inside the collision
box (rounded upper edge and corners, plywood plies on its edge; artistic, not measured), so that it
does not reach into the robot station it abuts. Dimensions are chosen to carry the box and the bin within the robot's reach;
the real bench's size is not known (``tasks/screw_sorting/params.py``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.screw_sorting.assets import sorting_shapes as shapes
from deploybench.tasks.screw_sorting.assets import sorting_surfaces as tex

DESIGN = "bench-9"
PX_PER_M = 1000  # resolution of the bench-top image (drawn once over the whole top, no repeat)
LEG = 0.060  # m: side of a leg's square tube
EDGE_R = 0.003  # m: the top's upper edge is rounded over by this much
CHAMFER = 0.0015  # m: the top's lower edge
CORNER_R = 0.008  # m: the top's four corners, in plan
EDGE_TILE = 0.25  # m of edge per repeat of the plywood-edge image
FOOT_H = 0.035  # m: levelling feet under the legs
STRETCHER_Z = 0.16  # m above the floor: the two low stretchers between the legs


@dataclass(frozen=True)
class BenchGeom:
    """Size of the bench top (m) and its height above the floor."""

    depth: float = 0.80  # along x
    width: float = 1.30  # along y
    thickness: float = 0.035
    height: float = 0.90  # top surface above the floor


def bench_parameters(g: BenchGeom) -> dict:
    return {**asdict(g), "design": DESIGN}


def _underbench(g: BenchGeom, frame: meshkit.Mesh, feet: meshkit.Mesh) -> tuple[meshkit.Mesh, meshkit.Mesh]:
    """Through-bolts on the legs and a bank of shallow steel parts drawers under the apron."""
    hardware, drawers = meshkit.Mesh(), meshkit.Mesh()
    lx, ly = g.depth / 2 - 0.05, g.width / 2 - 0.05
    for sx in (-1, 1):
        for sy in (-1, 1):
            centre = np.array([sx * lx, sy * ly, -g.thickness])
            for axis, outward in (("x", np.array([sx, 0, 0])), ("y", np.array([0, sy, 0]))):
                for drop in (0.021, 0.058):
                    face = centre + outward * LEG / 2 - [0, 0, drop]
                    hardware.add(meshkit.cylinder(0.011, 0.002, 16), face + outward * 0.001, axis)
                    hardware.add(meshkit.cylinder(0.0075, 0.005, 6, 0.0007), face + outward * 0.0045, axis)
    # Flush with the apron, clear of the legs and lower stretchers. Scale
    # down with the frame for narrower benches. Pulls face the aisle (+x).
    width = min(0.46, 2 * ly - LEG - 0.03)
    depth = min(0.50, 2 * lx - LEG)
    pitch = min(0.098, (g.height - g.thickness - STRETCHER_Z - 0.14) / 3)
    x, y, z = lx - 0.014, -ly + LEG / 2 + 0.015 + width / 2, -g.thickness - 0.08
    frame.add(meshkit.rounded_box((depth, width, 3 * pitch), 0.005, 2), (x - depth / 2, y, z - 1.5 * pitch))
    for i in range(3):
        mid = z - (i + 0.5) * pitch
        drawers.add(meshkit.rounded_box((0.015, width - 0.012, pitch - 0.006), 0.003, 3), (x + 0.0075, y, mid))
        # Folded channel with a dark finger recess, an aluminium lip and a label insert.
        feet.add(meshkit.rounded_box((0.006, width - 0.032, 0.029), 0.002, 2), (x + 0.018, y, mid + 0.016))
        hardware.add(meshkit.rounded_box((0.022, width - 0.032, 0.008), 0.002, 2), (x + 0.026, y, mid + 0.034))
        hardware.add(
            meshkit.rounded_box((0.002, width * 0.22, 0.017), 0.0008, 2), (x + 0.016, y - width * 0.32, mid - 0.02)
        )
    return hardware, drawers


def bench_mjcf(asset_dir: Path, g: BenchGeom, name: str = "workbench") -> Path:
    asset_dir.mkdir(parents=True, exist_ok=True)
    rows, cols = round(g.depth * PX_PER_M), round(g.width * PX_PER_M)
    surfaces.save_map(asset_dir / "tex_top.png", tex.bench_top(41, rows, cols))
    surfaces.save_map(asset_dir / "tex_frame.png", tex.plastic(42, base=(0.30, 0.31, 0.33)))
    surfaces.save_map(asset_dir / "tex_floor.png", tex.concrete(43))
    surfaces.save_map(asset_dir / "tex_edge.png", tex.plywood_edge(44))
    t, hx, hy = g.thickness, g.depth / 2, g.width / 2
    look = 'contype="0" conaffinity="0" density="0"'
    # collision: one box, not drawn. Look: the plywood top with its upper edge rounded over (the top image runs
    # over the round), the board's edge showing its plies, and a painted steel frame on levelling feet.
    geoms = [
        f'<geom name="top" type="box" size="{hx:.4f} {hy:.4f} {t / 2:.4f}" pos="0 0 {-t / 2:.4f}" '
        'rgba="0.5 0.5 0.5 0" group="3" friction="0.7 0.005 0.0001"/>',
        f'<geom name="top_face" type="mesh" mesh="top_face" material="wood" {look}/>',
        f'<geom name="top_edge" type="mesh" mesh="top_edge" material="ply" {look}/>',
        f'<geom name="frame" type="mesh" mesh="frame" material="frame" {look}/>',
        f'<geom name="feet" type="mesh" mesh="feet" material="foot" {look}/>',
    ]

    def outline(d: float) -> np.ndarray:
        """Plan outline of the top, ``d`` inside the collision box's, closed (first point repeated)."""
        pts = meshkit.rounded_rectangle(g.depth - 2 * d, g.width - 2 * d, CORNER_R - d, 5)
        return np.concatenate([pts, pts[:1]])

    def ring(d: float, z: float) -> np.ndarray:
        pts = outline(d)
        return np.concatenate([pts, np.full((len(pts), 1), z)], axis=1)

    def planar(points: np.ndarray) -> np.ndarray:  # the top image: rows along +x, columns along +y
        return np.stack([(points[:, 1] + hy) / g.width, (points[:, 0] + hx) / g.depth], axis=1)

    face = shapes.UvMesh()
    rows = [ring(EDGE_R, 0.0) * (0.0, 0.0, 1.0)]  # the middle of the top, then outwards and over the round
    rows += [ring(EDGE_R * (1 - math.sin(b)), -EDGE_R * (1 - math.cos(b))) for b in np.linspace(0, math.pi / 2, 5)]
    face.grid(np.stack(rows), np.stack([planar(r) for r in rows]), flip=True)
    face.write(asset_dir / "top_face.obj")
    edge = shapes.UvMesh()
    rows = [ring(0.0, -EDGE_R), ring(0.0, -t + CHAMFER), ring(CHAMFER, -t)]
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rows[0][:, :2], axis=0), axis=1))]) / EDGE_TILE
    edge.grid(
        np.stack(rows),
        np.stack([np.stack([along, np.full(len(along), -r[0, 2] / t)], axis=1) for r in rows]),
        flip=True,
    )
    under = ring(CHAMFER, -t)[:-1]
    edge.fan(
        (0.0, 0.0, -t), under, (0.0, 1.0), np.stack([under[:, 1] / EDGE_TILE, np.ones(len(under))], axis=1), flip=True
    )
    edge.write(asset_dir / "top_edge.obj")
    # frame: four legs of square tube with rounded corners, aprons under the top, stretchers near the floor
    frame, feet = meshkit.Mesh(), meshkit.Mesh()
    leg_h = g.height - t - FOOT_H
    lx, ly = hx - 0.05, hy - 0.05
    for sx in (1, -1):
        for sy in (1, -1):
            x, y = sx * lx, sy * ly
            frame.add(meshkit.rounded_box((LEG, LEG, leg_h), 0.006, 3), (x, y, -t - leg_h / 2))
            feet.add(meshkit.cylinder(0.007, FOOT_H, 12), (x, y, -g.height + FOOT_H / 2))  # threaded stem
            feet.add(meshkit.cylinder(0.011, 0.008, 6), (x, y, -g.height + FOOT_H - 0.006))  # its lock nut
            feet.add(meshkit.cylinder(0.024, 0.012, 24, 0.003), (x, y, -g.height + 0.006))  # the pad
    for sx in (1, -1):
        frame.add(meshkit.rounded_box((0.04, 2 * ly - LEG, 0.08), 0.004, 2), (sx * lx, 0.0, -t - 0.04))
        frame.add(meshkit.rounded_box((0.03, 2 * ly - LEG, 0.03), 0.004, 2), (sx * lx, 0.0, -g.height + STRETCHER_Z))
    for sy in (1, -1):
        frame.add(meshkit.rounded_box((2 * lx - LEG, 0.04, 0.08), 0.004, 2), (0.0, sy * ly, -t - 0.04))
    hardware, drawers = _underbench(g, frame, feet)
    for part, mesh in (("hardware", hardware), ("drawers", drawers)):
        mesh.write(asset_dir / f"{part}.obj")
        geoms.append(f'<geom name="{part}" type="mesh" mesh="{part}" material="{part}" {look}/>')
    frame.write(asset_dir / "frame.obj")
    feet.write(asset_dir / "feet.obj")
    xml = f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="t_top" type="2d" file="tex_top.png"/>
    <material name="wood" texture="t_top" specular="0.02" shininess="0.05"/>
    <texture name="t_edge" type="2d" file="tex_edge.png"/>
    <material name="ply" texture="t_edge" specular="0.02" shininess="0.05"/>
    <mesh name="top_face" file="top_face.obj" inertia="shell"/>
    <mesh name="top_edge" file="top_edge.obj" inertia="shell"/>
    <mesh name="frame" file="frame.obj" inertia="shell"/>
    <mesh name="feet" file="feet.obj" inertia="shell"/>
    <mesh name="hardware" file="hardware.obj" inertia="shell"/>
    <mesh name="drawers" file="drawers.obj" inertia="shell"/>
    <material name="hardware" rgba="0.71 0.74 0.76 1" specular="0.65" shininess="0.48"/>
    <material name="drawers" rgba="0.14 0.355 0.49 1" specular="0.28" shininess="0.3"/>
    <material name="foot" rgba="0.09 0.09 0.10 1" specular="0.3" shininess="0.4"/>
    <texture name="t_frame" type="cube" file="tex_frame.png"/>
    <material name="frame" texture="t_frame" specular="0.2" shininess="0.2"/>
  </asset>
  <worldbody>
    <body name="bench">
{chr(10).join("      " + x for x in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_bench_asset(g: BenchGeom, directory: Path) -> None:
    bench_mjcf(directory, g).rename(directory / "model.xml")


def bench_asset(g: BenchGeom, *, model_dir: str = "fixtures/workbench/v0") -> Path:
    parameters = bench_parameters(g)
    return resolve_model(model_dir, parameters, lambda d: build_bench_asset(g, d))
