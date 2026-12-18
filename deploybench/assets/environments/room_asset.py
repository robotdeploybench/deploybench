"""The standard room with a finish and a few props, drawn by code (visual only: nothing collides).

Frame: the world translated to the floor under the robot station (z = 0 on the floor), like the camshaft hall.
The footprint is ``fixtures.room.STANDARD_ROOM`` for every task; a palette sets the wall finish and the props:

* ``workshop``: light grey painted walls over a dark grey dado, a safety-yellow foot strip, and the props of
  ``workshop_props`` (braced steel racking with taped cartons and totes, a wooden pallet with a stack of cartons;
  the screw-sorting bench shop).
* ``plant``: white tiled walls over a pale-green dado, bare (no props; the artichoke plant).

Appearance is artistic, not measured and not copied; no text, logo or brand.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from deploybench.assets.environments.room import STANDARD_ROOM, RoomSpec, wall_slabs
from deploybench.assets.environments.workshop import props as workshop_props
from deploybench.assets.library import resolve_model
from deploybench.assets.materials import packing_paint as paint
from deploybench.assets.materials import sorting_surfaces, surfaces

DESIGNS = {"workshop": "room-2", "plant": "room-1"}  # bump a palette's design when its bytes change
PX = 512
SPLIT = 1.1  # m above the floor: dado below, wall above

PALETTES = {
    "workshop": {
        "hi": (0.80, 0.81, 0.79),
        "lo": (0.34, 0.35, 0.36),
        "seam": 0.78,
        "post": "0.30 0.32 0.35 1",
        "beam": "0.80 0.45 0.10 1",
        "crates": ("carton", "carton", "carton"),
        "stack": "carton",
    },
    "plant": {
        "hi": (0.90, 0.91, 0.90),
        "lo": (0.55, 0.72, 0.62),
        "seam": 0.72,
        "post": "0.72 0.74 0.76 1",
        "beam": "0.78 0.80 0.82 1",
        "crates": ("crate", "crate", "crate"),
        "stack": "crate",
        "props": False,  # bare room: no racking, crates or pallet
    },
}


def room_parameters(palette: str, room: RoomSpec = STANDARD_ROOM) -> dict:
    if palette not in PALETTES:
        raise ValueError(f"unknown room palette {palette!r}")
    return {**asdict(room), "palette": palette, "design": DESIGNS[palette]}


def _wall_tile(seed: int, base, seam: float, tile_rows: int, tile_cols: int) -> np.ndarray:
    """A 1 m wall tile: base colour, soft grime, and seams every ``1 / tile_cols`` m across, ``1 / tile_rows`` up."""
    rng = np.random.default_rng(seed)
    s = (PX, PX)
    img = np.ones((PX, PX, 3)) * base
    img *= (1 + 0.04 * paint.noise(rng, s, (4, 4)) + 0.02 * paint.noise(rng, s, (60, 60)))[..., None]
    rows = np.linspace(1, 0, PX)[:, None]
    img = paint.mix(
        img, tuple(0.55 * c for c in base), 0.25 * paint.smooth(0.6, 1.0, paint.noise(rng, s, (6, 6)) + 0.4 * rows)
    )
    for k in range(tile_cols):
        x = k * PX // tile_cols
        img[:, x : x + 2] *= seam
    for k in range(tile_rows):
        y = k * PX // tile_rows
        img[y : y + 2, :] *= seam
    return np.clip(img, 0, 1)


def _room_xml(p: dict) -> str:
    """The four walls and their foot strips (the same boxes for every palette)."""
    room = RoomSpec(p["x_min"], p["x_max"], p["y_half"], p["height"], p["thickness"])
    geoms: list[str] = []

    def box(name, c, half, material):
        geoms.append(
            f'<geom name="{name}" type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
            f'pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" material="{material}" contype="0" conaffinity="0" density="0" group="1"/>'
        )

    top = room.height
    for name, ((wx, wy), (hx, hy)) in wall_slabs(room).items():
        box(f"wall_{name}_lo", (wx, wy, SPLIT / 2), (hx, hy, SPLIT / 2), "wall_lo")
        box(f"wall_{name}_hi", (wx, wy, (SPLIT + top) / 2), (hx, hy, (top - SPLIT) / 2), "wall_hi")
        thin_x = hx < hy
        box(
            f"kick_{name}",
            (wx, wy, 0.05),
            (hx + 0.004 if thin_x else hx - 0.001, hy - 0.001 if thin_x else hy + 0.004, 0.05),
            "hazard",
        )

    return "\n".join("      " + g for g in geoms)


def _workshop_mjcf(directory: Path, p: dict, pal: dict) -> Path:
    """A room with props: the walls of ``_room_xml`` and the drawn props of ``workshop_props``, a mesh per material."""
    room = RoomSpec(p["x_min"], p["x_max"], p["y_half"], p["height"], p["thickness"])
    surfaces.save_map(directory / "tex_wall_lo.png", _wall_tile(81, pal["lo"], pal["seam"], 2, 2))
    surfaces.save_map(directory / "tex_wall_hi.png", _wall_tile(82, pal["hi"], pal["seam"], 1, 2))
    surfaces.save_map(directory / "tex_carton.png", sorting_surfaces.kraft(83))
    assets, geoms = [], []
    for name in workshop_props.write_workshop_props(directory, room):
        rgba, specular, shininess, tile = workshop_props.MATERIALS[name]
        texture = ' texture="t_carton"' if tile else f' rgba="{" ".join(f"{c:g}" for c in rgba)}"'
        assets.append(f'<material name="{name}"{texture} specular="{specular:g}" shininess="{shininess:g}"/>')
        assets.append(f'<mesh name="props_{name}" file="props_{name}.obj" inertia="shell"/>')
        geoms.append(
            f'      <geom name="props_{name}" type="mesh" mesh="props_{name}" material="{name}" '
            'contype="0" conaffinity="0" density="0" group="1"/>'
        )
    newline = "\n"
    xml = f"""<mujoco model="room_{p["palette"]}">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="t_lo" type="2d" file="tex_wall_lo.png"/>
    <texture name="t_hi" type="2d" file="tex_wall_hi.png"/>
    <texture name="t_carton" type="2d" file="tex_carton.png"/>
    <material name="wall_lo" texture="t_lo" texrepeat="1 1" texuniform="true" specular="0.1" shininess="0.2"/>
    <material name="wall_hi" texture="t_hi" texrepeat="1 1" texuniform="true" specular="0.05" shininess="0.1"/>
    <material name="hazard" rgba="0.92 0.74 0.10 1"/>
{newline.join("    " + a for a in assets)}
  </asset>
  <worldbody>
    <body name="room">
{_room_xml(p)}
{newline.join(geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = directory / f"room_{p['palette']}.xml"
    path.write_text(xml)
    return path


def room_mjcf(directory: Path, **p) -> Path:
    if p["design"] != DESIGNS.get(p["palette"]):
        raise ValueError(f"unknown room design {p['design']!r}")
    pal = PALETTES[p["palette"]]
    directory.mkdir(parents=True, exist_ok=True)
    if pal.get("props", True):
        return _workshop_mjcf(directory, p, pal)
    surfaces.save_map(directory / "tex_wall_lo.png", _wall_tile(81, pal["lo"], pal["seam"], 2, 2))
    surfaces.save_map(directory / "tex_wall_hi.png", _wall_tile(82, pal["hi"], pal["seam"], 1, 2))
    surfaces.save_map(directory / "tex_carton.png", paint.kraft(83, 256, 24))
    xml = f"""<mujoco model="room_{p["palette"]}">
  <compiler texturedir="."/>
  <asset>
    <texture name="t_lo" type="2d" file="tex_wall_lo.png"/>
    <texture name="t_hi" type="2d" file="tex_wall_hi.png"/>
    <texture name="t_carton" type="cube" file="tex_carton.png"/>
    <material name="wall_lo" texture="t_lo" texrepeat="1 1" texuniform="true" specular="0.1" shininess="0.2"/>
    <material name="wall_hi" texture="t_hi" texrepeat="1 1" texuniform="true" specular="0.05" shininess="0.1"/>
    <material name="carton" texture="t_carton" specular="0.05" shininess="0.1"/>
    <material name="crate" rgba="0.12 0.36 0.78 1" specular="0.35" shininess="0.4"/>
    <material name="post" rgba="{pal["post"]}" specular="0.4" shininess="0.4"/>
    <material name="beam" rgba="{pal["beam"]}" specular="0.4" shininess="0.4"/>
    <material name="steel" rgba="0.60 0.62 0.63 1" specular="0.4" shininess="0.3"/>
    <material name="hazard" rgba="0.92 0.74 0.10 1"/>
  </asset>
  <worldbody>
    <body name="room">
{_room_xml(p)}
    </body>
  </worldbody>
</mujoco>
"""
    path = directory / f"room_{p['palette']}.xml"
    path.write_text(xml)
    return path


def build_room_asset(parameters: dict, directory: Path) -> None:
    room_mjcf(directory, **parameters).rename(directory / "model.xml")


def room_asset(palette: str, *, model_dir: str | None = None) -> Path:
    """The packaged room of ``palette`` (default ``fixtures/room_<palette>/v0``)."""
    parameters = room_parameters(palette)
    return resolve_model(
        model_dir or f"fixtures/room_{palette}/v0", parameters, lambda d: build_room_asset(parameters, d)
    )
