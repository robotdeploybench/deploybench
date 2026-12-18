"""Visual background for screw_sorting."""

from pathlib import Path

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.room import RoomSpec
from deploybench.tasks.common.assets.fixtures.room_asset import room_parameters, room_xml, wall_tile
from deploybench.tasks.screw_sorting.assets import sorting_surfaces, workshop_props

PARAMETERS = room_parameters("workshop", "room-2")
PALETTE = {
    "hi": (0.80, 0.81, 0.79),
    "lo": (0.34, 0.35, 0.36),
    "seam": 0.78,
}


def room_mjcf(directory: Path, **p) -> Path:
    if p["palette"] != PARAMETERS["palette"] or p["design"] != PARAMETERS["design"]:
        raise ValueError(f"unknown room design {p['design']!r}")
    pal = PALETTE
    directory.mkdir(parents=True, exist_ok=True)
    room = RoomSpec(p["x_min"], p["x_max"], p["y_half"], p["height"], p["thickness"])
    surfaces.save_map(directory / "tex_wall_lo.png", wall_tile(81, pal["lo"], pal["seam"], 2, 2))
    surfaces.save_map(directory / "tex_wall_hi.png", wall_tile(82, pal["hi"], pal["seam"], 1, 2))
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
{room_xml(p)}
{newline.join(geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = directory / f"room_{p['palette']}.xml"
    path.write_text(xml)
    return path


def build_room_asset(parameters: dict, directory: Path) -> None:
    room_mjcf(directory, **parameters).rename(directory / "model.xml")


def room_asset(*, model_dir: str = "fixtures/room_workshop/v0") -> Path:
    return resolve_model(model_dir, PARAMETERS, lambda d: build_room_asset(PARAMETERS, d))
