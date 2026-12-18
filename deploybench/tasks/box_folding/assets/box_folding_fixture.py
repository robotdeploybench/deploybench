"""Butcher-block bench of BoxFolding-v0: the table the ALOHA arms and the cardboard blank stand on.

Frame of the fixture: origin at the centre of the top surface, ``x`` along the long side (the two arm bases face
each other along it), ``y`` across, ``z`` up; the file is attached at the world origin. The top collides as one
box; the maple strips, the edge banding, the legs and the aprons are visual only (nothing in the task reaches them).
The look is artistic, not measured: ``aloha_surfaces.maple_bench_top``, a seeded procedural maple butcher block (narrow
strips that run along ``x`` with end joints, pale and orange pieces side by side, grain, knots, fine splits).

The default size is that of the table of Menagerie's ALOHA scene (1.21 x 0.76 m, top at the origin, floor 0.90 m
below), so the arm bases that model places at x = +/-0.469 stand on it. Bump ``DESIGN`` whenever the generated
bytes change without a parameter change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.box_folding.assets import aloha_surfaces
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "box_folding-bench-4"  # part of the asset parameters, so that cached older designs are rebuilt
PX_PER_M = 1100  # resolution of the top image (drawn once over the whole top, no repeat)
FAR_STRIP = (
    0.12  # m, visual strip of the top beyond the far edge (the footage shows the bench past the frame's far rail)
)
TINT = np.array((0.94, 0.94, 0.91))  # more orange than the generator's maple
CONTRAST = 1.08
LEG = 0.060  # m, square leg


def _grade(img: np.ndarray) -> np.ndarray:
    """Warmer and more contrasty than the generator's maple (the footage's bench shows dark knots and pale pieces)."""
    mean = img.mean(axis=(0, 1))
    return np.clip((mean + CONTRAST * (img - mean)) * TINT, 0.0, 1.0)


def fixture_parameters(length: float, width: float, thickness: float, height: float) -> dict:
    """Parameters of one bench variant: top length (x), width (y), thickness and height above the floor."""
    return {"length": length, "width": width, "thickness": thickness, "height": height, "design": DESIGN}


# Accessories for the ALOHA base plates only. Other robot cards have their own station.
MOUNT_COLOURS = {
    "clamp": (0.94, 0.29, 0.045, 1),
    "fastener": (0.62, 0.65, 0.68, 1),
    "loom": (0.078, 0.082, 0.092, 1),
}


def _mount_hardware(directory: Path) -> None:
    """A pair of gusseted orange brackets, socket screws and a cable run to each ALOHA portal."""
    clamp, steel, loom = meshkit.Mesh(), meshkit.Mesh(), meshkit.Mesh()
    for sign in (-1, 1):
        # Plate top is at 29 mm. Leave the rotating shoulder clear of the outboard bracket.
        x, y = sign * 0.535, -0.084
        clamp.add(meshkit.rounded_box((0.055, 0.044, 0.008), 0.002), (x, y, 0.033))
        clamp.add(meshkit.rounded_box((0.010, 0.044, 0.067), 0.003), (x - sign * 0.022, y, 0.069))
        rib = np.array([[-0.019, 0.037], [0.018, 0.037], [0.018, 0.093]])
        for dy in (-0.016, 0.016):
            # The y-axis extrusion maps section coordinates to (x, -z).
            section = rib * (-sign, -1)
            clamp.add(meshkit.prism(section[::sign], 0.005), (x, y + dy, 0), "y")
        for bx, by, z in (
            (0.546, y, 0.037),
            (0.43, -0.097, 0.029),
            (0.43, 0.057, 0.029),
            (0.60, 0.369, 0.020),
            (0.43, 0.369, 0.020),
        ):
            steel.add(meshkit.cylinder(0.006, 0.0035, 16, 0.0006), (sign * bx, by, z + 0.00175))
            loom.add(meshkit.cylinder(0.0027, 0.0004, 6), (sign * bx, by, z + 0.0035))
        # Sweep the cable along a curved strain-relief path above the rail, then clip it to the upright.
        u = np.linspace(0, 1, 25)[:, None]
        controls = np.array([(0.63, -0.04, 0.062), (0.65, -0.20, 0.19), (0.582, -0.235, 0.055), (0.582, -0.37, 0.20)])
        curve = np.hstack(((1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u**2 * (1 - u), u**3)) @ controls
        curve[:, 0] *= sign
        for start, end in zip(curve[:-1], curve[1:], strict=True):
            delta = end - start
            z = delta / np.linalg.norm(delta)
            side = np.cross([1, 0, 0], z)
            side /= np.linalg.norm(side)
            verts, faces = meshkit.cylinder(0.004, np.linalg.norm(delta) + 0.001, 10)
            loom.add((verts @ np.array([side, np.cross(z, side), z]), faces), (start + end) / 2)
        loom.add(meshkit.cylinder(0.004, 0.408, 12), (sign * 0.582, -0.37, 0.402))
        for z in (0.205, 0.4, 0.602):
            steel.add(meshkit.rounded_box((0.032, 0.011, 0.007), 0.001), (sign * 0.59, -0.37, z))
    for key, mesh in (("clamp", clamp), ("fastener", steel), ("loom", loom)):
        mesh.write(directory / f"{key}.obj")


def fixture_mjcf(asset_dir: Path, parameters: dict, name: str = "box_folding_bench") -> Path:
    if parameters["design"] != DESIGN:
        raise ValueError(f"unknown bench design {parameters['design']!r}")
    p = parameters
    if min(p["length"], p["width"], p["thickness"]) <= 0 or p["height"] <= p["thickness"]:
        raise ValueError("bench dimensions must be positive and the top thinner than the bench is high")
    asset_dir.mkdir(parents=True, exist_ok=True)
    _mount_hardware(asset_dir)
    t, hx, hy = p["thickness"], p["length"] / 2, p["width"] / 2
    surfaces.save_map(
        asset_dir / "tex_top.png", _grade(aloha_surfaces.maple_bench_top(p["length"], p["width"] + FAR_STRIP, PX_PER_M))
    )
    quad = [
        f"v {-hx:.4f} {-hy:.4f} 0.0000", f"v {hx:.4f} {-hy:.4f} 0.0000",
        f"v {hx:.4f} {hy + FAR_STRIP:.4f} 0.0000", f"v {-hx:.4f} {hy + FAR_STRIP:.4f} 0.0000",
        "vt 0 1", "vt 0 0", "vt 1 0", "vt 1 1", "f 1/1 2/2 3/3", "f 1/1 3/3 4/4",
    ]  # fmt: skip
    (asset_dir / "top.obj").write_text("\n".join(quad) + "\n")
    geoms = [
        f'<geom name="top" type="box" size="{hx:.4f} {hy:.4f} {t / 2:.4f}" pos="0 0 {-t / 2:.4f}" '
        'rgba="0.5 0.5 0.5 0" group="3" friction="0.7 0.005 0.0001"/>',
        f'<geom name="top_sides" type="box" size="{hx:.4f} {hy + FAR_STRIP / 2:.4f} {t / 2 - 0.0004:.4f}" '
        f'pos="0 {FAR_STRIP / 2:.4f} {-t / 2 - 0.0004:.4f}" '
        'material="wood_side" contype="0" conaffinity="0" density="0"/>',
        '<geom name="top_face" type="mesh" mesh="top_quad" material="wood" contype="0" conaffinity="0" density="0"/>',
    ]
    leg_h = p["height"] - t
    foot = min(leg_h / 6, 0.045)
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        geoms.append(
            f'<geom name="leg{i}" type="box" size="{LEG / 2:.4f} {LEG / 2:.4f} {(leg_h - foot) / 2:.4f}" '
            f'pos="{sx * (hx - 0.06):.4f} {sy * (hy - 0.06):.4f} {-t - (leg_h - foot) / 2:.4f}" material="legs" '
            'contype="0" conaffinity="0" density="0"/>'
        )
        for key, radius, low, high, material in (("pad", 0.038, 0, 0.4, "rubber"), ("stem", 0.014, 0.4, 1, "steel")):
            geoms.append(
                f'<geom name="{key}{i}" type="cylinder" size="{radius} {foot * (high - low) / 2:.5f}" '
                f'pos="{sx * (hx - 0.06):.4f} {sy * (hy - 0.06):.4f} {-p["height"] + foot * (low + high) / 2:.5f}" '
                f'material="{material}" contype="0" conaffinity="0" density="0"/>'
            )
    for i, sx in enumerate((1, -1)):
        geoms.append(
            f'<geom name="stretcher{i}" type="box" size="0.022 {hy - 0.08:.4f} 0.03" '
            f'pos="{sx * (hx - 0.06):.4f} 0 {-t - 0.75 * leg_h:.4f}" '
            'material="legs" contype="0" conaffinity="0" density="0"/>'
        )
        geoms.append(
            f'<geom name="apron_x{i}" type="box" size="0.02 {hy - 0.06:.4f} 0.05" pos="{sx * (hx - 0.06):.4f} 0 {-t - 0.05:.4f}" '
            'material="legs" contype="0" conaffinity="0" density="0"/>'
        )
    for i, sy in enumerate((1, -1)):
        geoms.append(
            f'<geom name="apron_y{i}" type="box" size="{hx - 0.06:.4f} 0.02 0.05" pos="0 {sy * (hy - 0.06):.4f} {-t - 0.05:.4f}" '
            'material="legs" contype="0" conaffinity="0" density="0"/>'
        )
    geoms.append(
        f'<geom name="shelf" type="box" size="{hx - 0.082:.4f} {hy - 0.07:.4f} 0.014" '
        f'pos="0 0 {-t - 0.75 * leg_h:.4f}" material="legs" contype="0" conaffinity="0" density="0"/>'
    )
    body = "\n      ".join(geoms)
    path = asset_dir / f"{name}.xml"
    path.write_text(f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="t_top" type="2d" file="tex_top.png"/>
    <material name="wood" texture="t_top" specular="0.04" shininess="0.08"/>
    <material name="wood_side" rgba="0.70 0.54 0.34 1" specular="0.03" shininess="0.05"/>
    <material name="legs" rgba="0.24 0.28 0.32 1" specular="0.32" shininess="0.4"/>
    <material name="steel" rgba="0.62 0.65 0.68 1" specular="0.65" shininess="0.6"/>
    <material name="rubber" rgba="0.07 0.07 0.08 1" specular="0.08" shininess="0.2"/>
    <mesh name="top_quad" file="top.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="bench">
      {body}
    </body>
  </worldbody>
</mujoco>
""")
    return path


def build_fixture_asset(parameters: dict, directory: Path) -> None:
    """Export the fixture as ``model.xml``, loadable directly by MuJoCo."""
    fixture_mjcf(directory, parameters).rename(directory / "model.xml")


def fixture_asset(
    length: float,
    width: float,
    thickness: float,
    height: float,
    *,
    model_dir: str = "fixtures/box_folding_bench/v0",
) -> Path:
    parameters = fixture_parameters(length, width, thickness, height)
    return resolve_model(model_dir, parameters, lambda d: build_fixture_asset(parameters, d))
