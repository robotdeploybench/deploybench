"""Workshop behind the BoxFolding-v0 bench: shelving, cartons, drums, the concrete floor (visual only).

Frame of the fixture: the world frame of the work cell (origin at the centre of the bench top, ``+x`` along the long
side, ``+y`` away from the front camera, ``z`` up); the file is attached at the world origin and its body ``workshop``
carries every mesh. Every geom is **visual only** (``contype = conaffinity = 0``, ``density = 0``): nothing collides
with it, it adds no mass and (being static) no degree of freedom, and it stands at least 0.5 m behind the bench.

The meshes and textures are the build-time generators of ``aloha_props`` and ``aloha_surfaces`` (NumPy, no Blender at
run time); the background boxes and the floor image ``tex_floor.png`` (the scene builder gives it
to the world floor) are added here. The look is artistic, not measured and not copied from the footage: no
brand, text or logo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deploybench.assets.environments.box_folding_workshop import props as aloha_props
from deploybench.assets.library import resolve_model
from deploybench.assets.materials import aloha_surfaces, surfaces

DESIGN = "box_folding-workshop-10"
FLOOR_TILE_M = 2.0  # metres covered by the concrete image (``workshop_concrete`` size_m)


def workshop_parameters(
    floor_z: float = -0.9,
    scale: float = 0.55,
    x: float = 0.07,
    y: float = 1.2,
    z: float = -0.62,
    drum_dx: float = 0.45,
) -> dict:
    """Props scale, the world position of the props frame's origin (under the rack; ``z`` is raised so that the lower
    shelf stands at about the bench height, which is what the front camera sees), the drums' shift towards the rack
    (``drum_dx``, props metres before scaling), and the floor height (for the back wall)."""
    return {
        "floor_z": floor_z, "scale": scale, "x": x, "y": y, "z": z, "drum_dx": drum_dx,
        "design": DESIGN,
    }  # fmt: skip


ORANGE_RGBA = "0.86 0.30 0.04 1"  # orange bins on the background shelves


def workshop_mjcf(asset_dir: Path, parameters: dict, name: str = "box_folding_workshop") -> Path:
    if parameters["design"] != DESIGN:
        raise ValueError(f"unknown workshop design {parameters['design']!r}")
    p = parameters
    asset_dir.mkdir(parents=True, exist_ok=True)
    textures = aloha_surfaces.write_aloha_textures(asset_dir)
    specs = []
    for part in aloha_props.workshop_parts(p["scale"]):
        if part.name == "drums":  # the drums stand closer to the rack than in the generator's layout
            part.verts = [np.asarray(v) + np.array([p["drum_dx"] * p["scale"], 0.0, 0.0]) for v in part.verts]
        obj = aloha_props.write_obj(asset_dir / f"aloha_{part.name}.obj", part)
        specs.append({"name": part.name, "obj": obj, "texture": textures.get(part.texture), "rgba": part.rgba})
    concrete = aloha_surfaces.workshop_concrete(size_m=FLOOR_TILE_M)
    surfaces.save_map(asset_dir / "tex_floor.png", concrete * (0.78, 0.85, 0.94))
    used = {Path(sp["texture"]) for sp in specs if sp["texture"] is not None}
    for png in textures.values():  # keep only the images a part uses
        if Path(png) not in used:
            Path(png).unlink()
    assets, geoms = [], []
    for s in specs:
        n = s["name"]
        assets.append(f'<mesh name="m_{n}" file="{Path(s["obj"]).name}"/>')
        if s["texture"] is not None:
            tex = Path(s["texture"]).name
            assets.append(f'<texture name="t_{n}" type="2d" file="{tex}"/>')
            assets.append(f'<material name="{n}" texture="t_{n}" specular="0.10" shininess="0.15"/>')
        else:
            rgba = " ".join(f"{c:g}" for c in s["rgba"])
            assets.append(f'<material name="{n}" rgba="{rgba}" specular="0.15" shininess="0.2"/>')
        geoms.append(f'<geom name="g_{n}" type="mesh" mesh="m_{n}" material="{n}" {_VISUAL}/>')
    assets.append(f'<material name="orange" rgba="{ORANGE_RGBA}" specular="0.25" shininess="0.3"/>')
    assets.append('<material name="wall" rgba="0.34 0.32 0.29 1" specular="0.02" shininess="0.02"/>')
    assets.append('<material name="bin_blue" rgba="0.08 0.26 0.62 1" specular="0.2" shininess="0.3"/>')
    assets.append('<material name="parcel" rgba="0.78 0.76 0.70 1" specular="0.05" shininess="0.1"/>')
    assets.append('<material name="case_black" rgba="0.04 0.04 0.04 1" specular="0.1" shininess="0.2"/>')
    assets.append('<material name="tape" rgba="0.62 0.50 0.34 1" specular="0.35" shininess="0.5"/>')
    zf = p["floor_z"]
    extras = []
    extras.append(  # the back wall: dark, so that no sky or floor shows behind the shelving
        f'<geom name="wall" type="box" size="6 0.02 {(2.6 - zf) / 2:.4f}" pos="0 {p["y"] + 1.2:.4f} {(2.6 + zf) / 2:.4f}" '
        f'material="wall" {_VISUAL}/>'
    )
    extras += _supports(p)
    for part in _clutter_parts(p):  # shelf boards, bins, parcels, cartons and a second drum, in the world frame
        obj = aloha_props.write_obj(asset_dir / f"bg_{part.name}.obj", part)
        assets.append(f'<mesh name="m_bg_{part.name}" file="{obj.name}"/>')
        extras.append(
            f'<geom name="g_bg_{part.name}" type="mesh" mesh="m_bg_{part.name}" material="{part.name}" {_VISUAL}/>'
        )
    boxes = "\n      ".join(extras)
    body = "\n      ".join(geoms)
    asset = "\n    ".join(assets)
    path = asset_dir / f"{name}.xml"
    path.write_text(f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <asset>
    {asset}
  </asset>
  <worldbody>
    <body name="workshop">
      <body name="props" pos="{p["x"]:.4f} {p["y"]:.4f} {p["z"]:.4f}">
      {body}
      </body>
      {boxes}
    </body>
  </worldbody>
</mujoco>
""")
    return path


_VISUAL = 'contype="0" conaffinity="0" density="0"'


def _supports(p: dict) -> list[str]:
    """Legs that carry the rack, the column and the drum stack down to the floor: the props frame is raised
    (``z``) so that the lower shelf shows at bench height, which would otherwise leave them in the air."""
    k, zf = p["scale"], p["floor_z"]

    def span(x: float, y: float, bottom: float) -> tuple:  # props frame (x, y) and lowest z -> centre, half height
        top = p["z"] + bottom * k
        return (p["x"] + x * k, p["y"] + y * k, (top + zf) / 2), (top - zf) / 2

    out = []
    for name, x, y, size in (
        ("leg_left", -0.18, 0.08, (0.11, 0.16)),
        ("leg_right", 1.85, 0.08, (0.11, 0.16)),
        ("leg_column", -1.32, 0.62, (0.12, 0.34)),
    ):
        centre, half = span(x, y, 0.0)
        out.append(_box(name, "dark_iron", centre, (size[0] * k / 2, size[1] * k / 2, half)))
    (cx, cy, cz), half = span(-1.67 + p["drum_dx"], 0.03, 0.10)
    out.append(
        f'<geom name="drum_plinth" type="cylinder" size="{0.38 * k:.4f} {half:.4f}" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
        f'material="drums" {_VISUAL}/>'
    )
    return out


def _box(name: str, material: str, centre: tuple, half: tuple) -> str:
    c, h = (" ".join(f"{v:.4f}" for v in t) for t in (centre, half))
    return f'<geom name="{name}" type="box" size="{h}" pos="{c}" material="{material}" {_VISUAL}/>'


def _clutter_parts(p: dict) -> list:
    """The things that fill the background, drawn with eased edges (world frame, one mesh per material): a second
    shelf board with storage bins and parcels, a low worktop with parts at the left, a shelf unit behind it and a
    second drum right of the rack."""
    y, zf = p["y"], p["floor_z"]
    make = aloha_props.Part
    steel = make("steel", texture="painted_steel", tile=0.6)
    kraft = make("cartons", texture="kraft_outer", tile=0.5)
    wood = make("maple_top", texture="maple", tile=1.8)
    blue, orange, black = make("bin_blue"), make("orange"), make("case_black")
    parcel, tape, body, drum = make("parcel"), make("tape"), make("wall"), make("drums")
    # second shelf board of the rack, with bins and parcels
    steel.box((0.53, y + 0.10, 0.29), (1.10, 0.40, 0.024), bevel=0.004)
    aloha_props._tote(blue, (0.14, y + 0.08, 0.352), (0.20, 0.16, 0.10))
    aloha_props._tote(orange, (0.37, y + 0.10, 0.342), (0.12, 0.10, 0.08))
    aloha_props._closed_carton(parcel, tape, (0.62, y + 0.06, 0.362), (0.24, 0.16, 0.12), yaw=0.06)
    aloha_props._tote(black, (0.93, y + 0.10, 0.342), (0.16, 0.14, 0.08))
    # Shelf-edge label channel, blank cards on the bins, and picking labels on the two cartons below.
    steel.box((0.53, y - 0.103, 0.286), (1.10, 0.008, 0.038), bevel=0.002)
    for x, depth, z, w in ((0.14, 0.0, 0.347, 0.060), (0.37, 0.05, 0.338, 0.034), (0.93, 0.03, 0.338, 0.046)):
        parcel.box((x, y + depth - 0.008, z), (w, 0.002, 0.018))
        parcel.box((x, y - 0.108, 0.286), (0.092, 0.002, 0.022))
    scale = p["scale"]
    for x, front, height in ((0.37, -0.12, 1.36), (1.34, -0.085, 1.34)):
        cx, cy, cz = p["x"] + x * scale, y + front * scale, p["z"] + height * scale
        parcel.box((cx, cy - 0.001, cz), (0.108, 0.002, 0.068))
        for n, width in enumerate((3, 1, 1, 2, 1, 3, 2, 2, 1, 3, 1, 2)):
            black.box((cx - 0.040 + n * 0.007, cy - 0.0025, cz - 0.009), (width * 0.0015, 0.001, 0.025))
        blue.box((cx - 0.020, cy - 0.0025, cz + 0.017), (0.048, 0.001, 0.009))
    # A low runner of spare bins below the stock shelf.
    shelf_z = p["z"] + 0.29 * scale
    steel.box((0.53, y + 0.08, shelf_z - 0.012), (1.10, 0.38, 0.024), bevel=0.003)
    for k, bin_part in enumerate((blue, blue, orange, blue)):
        cx = 0.135 + k * 0.258
        bin_part.box((cx, y + 0.06, shelf_z + 0.09), (0.222, 0.26, 0.18), bevel=0.008)
        bin_part.box((cx, y + 0.06, shelf_z + 0.176), (0.234, 0.27, 0.016), bevel=0.003)
        black.box((cx, y - 0.071, shelf_z + 0.139), (0.082, 0.004, 0.021), bevel=0.001)
    # low worktop at the left, with parts on it
    wood.box((-1.35, y - 0.05, 0.06), (1.00, 0.60, 0.04), bevel=0.006)
    body.box((-1.35, y - 0.05, (0.04 + zf) / 2), (0.96, 0.56, 0.04 - zf), bevel=0.006)
    aloha_props._closed_carton(kraft, tape, (-1.12, y - 0.08, 0.13), (0.20, 0.16, 0.10), yaw=-0.12)
    aloha_props._closed_carton(kraft, tape, (-1.58, y, 0.15), (0.28, 0.24, 0.14), yaw=0.08)
    black.box((-1.33, y - 0.12, 0.10), (0.20, 0.12, 0.04), bevel=0.008)
    aloha_props._tote(blue, (-1.72, y - 0.27, 0.12), (0.14, 0.10, 0.08))
    # Sheet-metal drawers with folded pull lips beneath the neighbouring workbench.
    for cx in (-1.58, -1.12):
        for i in range(5):
            z = -0.045 - 0.15 * i
            steel.box((cx, y - 0.338, z), (0.445, 0.018, 0.137), bevel=0.004)
            black.box((cx, y - 0.36, z + 0.032), (0.34, 0.032, 0.023), bevel=0.004)
            parcel.box((cx - 0.126, y - 0.348, z - 0.024), (0.082, 0.002, 0.029))
    # shelf unit behind it
    for x in (-1.90, -0.88):
        steel.box((x, y + 0.20, (1.0 + zf) / 2), (0.06, 0.06, 1.0 - zf), bevel=0.006)
    for z in (0.36, 0.62):
        steel.box((-1.39, y + 0.20, z), (1.08, 0.40, 0.024), bevel=0.004)
    aloha_props._closed_carton(kraft, tape, (-1.55, y + 0.20, 0.44), (0.32, 0.28, 0.14), yaw=0.05)
    aloha_props._closed_carton(parcel, tape, (-1.10, y + 0.20, 0.42), (0.20, 0.24, 0.10), yaw=-0.07)
    aloha_props._tote(blue, (-1.30, y + 0.20, 0.70), (0.24, 0.20, 0.14))
    aloha_props._tote(orange, (-0.98, y + 0.20, 0.68), (0.12, 0.12, 0.10))
    # a second drum, right of the rack, standing on the floor
    aloha_props._drum(drum, 1.38, y - 0.2, (0.25 + zf) / 2, radius=0.2, height=0.25 - zf)
    return [steel, kraft, wood, blue, orange, black, parcel, tape, body, drum]


def build_workshop_asset(parameters: dict, directory: Path) -> None:
    """Export the fixture as ``model.xml``, loadable directly by MuJoCo."""
    workshop_mjcf(directory, parameters).rename(directory / "model.xml")


def workshop_asset(*, model_dir: str = "fixtures/box_folding_workshop/v0", **overrides: float) -> Path:
    parameters = workshop_parameters(**overrides)
    return resolve_model(model_dir, parameters, lambda d: build_workshop_asset(parameters, d))
