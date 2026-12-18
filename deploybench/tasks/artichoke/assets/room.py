"""Visual background for artichoke."""

from pathlib import Path

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.room_asset import room_parameters, room_xml, wall_tile

PARAMETERS = room_parameters("plant", "room-1")
PALETTE = {
    "hi": (0.90, 0.91, 0.90),
    "lo": (0.55, 0.72, 0.62),
    "seam": 0.72,
    "post": "0.72 0.74 0.76 1",
    "beam": "0.78 0.80 0.82 1",
}


def room_mjcf(directory: Path, **p) -> Path:
    if p["palette"] != PARAMETERS["palette"] or p["design"] != PARAMETERS["design"]:
        raise ValueError(f"unknown room design {p['design']!r}")
    pal = PALETTE
    directory.mkdir(parents=True, exist_ok=True)
    surfaces.save_map(directory / "tex_wall_lo.png", wall_tile(81, pal["lo"], pal["seam"], 2, 2))
    surfaces.save_map(directory / "tex_wall_hi.png", wall_tile(82, pal["hi"], pal["seam"], 1, 2))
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
{room_xml(p)}
    </body>
  </worldbody>
</mujoco>
"""
    path = directory / f"room_{p['palette']}.xml"
    path.write_text(xml)
    return path


def build_room_asset(parameters: dict, directory: Path) -> None:
    room_mjcf(directory, **parameters).rename(directory / "model.xml")


def room_asset(*, model_dir: str = "fixtures/room_plant/v0") -> Path:
    return resolve_model(model_dir, PARAMETERS, lambda d: build_room_asset(PARAMETERS, d))
