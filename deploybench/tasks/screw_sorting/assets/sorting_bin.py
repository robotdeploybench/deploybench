"""Three-compartment storage bin of the screw-sorting task, drawn by code.

A row of three dark-grey plastic storage bins that stands on the bench, each holding one type of
fastener. Dimensions are estimated (``tasks/screw_sorting/params.py``); the compartment pitch is derived
from the hand-tracking data.

Bin frame (metres): origin at the centre of the footprint on the bench top, +x towards the back wall
(away from the operator), +y across the compartments, +z up. Compartment ``k`` (0 .. n-1) is centred
at ``y = (k - (n - 1) / 2) * pitch``.

Collision: a flat floor per compartment ``fill_h`` above the bench (dropped parts land on it), the
back wall, the low front lip, and the side walls and dividers, which slope from the back wall's height
down to the lip (convex prisms).

Look (visual only: no contact, no mass), after the head-camera frames of the source: ribbed dark-grey
plastic with lighter top edges; per compartment an empty dark floor drawn at the collision floor, an
orange lid standing open at the back with a white label strip, a clear ticket pocket clipped in front
of it, a translucent divider that closes off a rear pocket, and a sloped label holder on the front
with a printed label behind a clear window, whose pictogram shows the screw the compartment takes.
A controller that reaches behind the divider (``DIVIDER_X``) would pass through these looks, which
have no collision.

The collision walls are hidden (geom group 3). What is seen of them is a moulded shell drawn on the
same walls with eased rims and rounded top corners, rounded beads along the tops, rounded ribs outside
and lids with rounded edges on hinges (one mesh per material, ``meshkit`` and ``sorting_shapes``).
Shell, beads and ribs stay within 5 mm of a collision wall (tested). Artistic, not measured.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces, tslot
from deploybench.tasks.screw_sorting.assets import sorting_shapes as shapes
from deploybench.tasks.screw_sorting.assets import sorting_surfaces as tex

DESIGN = "bin-9"
_RX90 = "0.7071068 0.7071068 0 0"  # turns a prism's extrusion axis (z) into -y and its y into z
_LOOK = 'contype="0" conaffinity="0" density="0"'
DIVIDER_X = 0.050  # m: foot of the translucent divider, from the bin centre towards the back wall
DIVIDER_LEAN = 12.0  # deg: the divider leans back, its top towards the back wall
EASE = 0.0008  # m: how far the rims of the moulded walls are cut back
CORNER = (0.006, 0.004)  # m: radius of a side wall's top corner at the back wall and at the lip
BEAD_PROUD = 0.0005  # m: the top beads stand this far above the walls they run along
HOLDER = (0.018, 0.024)  # m: the sloped label holder's foot stands this far in front of the lip, this high


@dataclass(frozen=True)
class BinGeom:
    """Geometry of the bin (m). Provenance of each value: ``tasks/screw_sorting/params.py``."""

    n_compartments: int = 3
    inner_w: float = 0.087  # compartment width: the hand-dwell pitch (0.090 m) minus one wall
    wall: float = 0.003
    depth: float = 0.190  # outer, along x (assumed)
    h_back: float = 0.115  # back wall and the top of the side walls at the back (assumed)
    lip_h: float = 0.050  # front lip (assumed)
    fill_h: float = 0.040  # floor of each compartment above the bench (assumed)
    kinds: tuple[int, ...] = (2, 1, 0)  # fastener type held by compartment k, k counted from -y (as in the source)

    @property
    def pitch(self) -> float:
        return self.inner_w + self.wall

    @property
    def width(self) -> float:
        return self.n_compartments * self.inner_w + (self.n_compartments + 1) * self.wall

    @property
    def inner_depth(self) -> float:
        return self.depth - 2 * self.wall

    def compartment_y(self, k: int) -> float:
        return (k - (self.n_compartments - 1) / 2) * self.pitch


def bin_parameters(g: BinGeom) -> dict:
    return {**asdict(g), "design": DESIGN}


def _write_quad(path: Path, half_w: float, half_h: float) -> None:
    """A vertical quad facing -x (towards the operator) with texture coordinates 0..1."""
    lines = [
        f"v 0 {-half_w:.5f} {-half_h:.5f}", f"v 0 {half_w:.5f} {-half_h:.5f}",
        f"v 0 {half_w:.5f} {half_h:.5f}", f"v 0 {-half_w:.5f} {half_h:.5f}",
        "vt 1 0", "vt 0 0", "vt 0 1", "vt 1 1", "f 1/1 4/4 3/3", "f 1/1 3/3 2/2",
    ]  # fmt: skip
    path.write_text("\n".join(lines) + "\n")


def _write_floor(path: Path, x0: float, x1: float, half_w: float) -> None:
    """A horizontal quad over x0..x1 and -half_w..half_w, texture rows along +x, columns along +y."""
    lines = [
        f"v {x0:.5f} {-half_w:.5f} 0", f"v {x1:.5f} {-half_w:.5f} 0",
        f"v {x1:.5f} {half_w:.5f} 0", f"v {x0:.5f} {half_w:.5f} 0",
        "vt 0 1", "vt 0 0", "vt 1 0", "vt 1 1", "f 1/1 2/2 3/3", "f 1/1 3/3 4/4",
    ]  # fmt: skip
    path.write_text("\n".join(lines) + "\n")


def _fmt(v) -> str:
    return " ".join(f"{float(x):.5f}" for x in v)


def bin_mjcf(asset_dir: Path, g: BinGeom, name: str = "sorting_bin") -> Path:
    asset_dir.mkdir(parents=True, exist_ok=True)
    n, w, h = g.n_compartments, g.wall, g.h_back
    surfaces.save_map(asset_dir / "tex_plastic.png", tex.plastic(21, base=(0.31, 0.325, 0.34)))
    surfaces.save_map(asset_dir / "tex_orange.png", tex.orange_plastic(22))
    surfaces.save_map(asset_dir / "tex_lid_label.png", tex.lid_label(23))
    meshes, geoms = [], []
    # the drawn layer, one mesh per material, in the bin's frame (visual only)
    shell, rim, ribs, lids = meshkit.Mesh(), meshkit.Mesh(), meshkit.Mesh(), meshkit.Mesh()
    clips, guides = meshkit.Mesh(), meshkit.Mesh()
    hx_in = g.inner_depth / 2
    lean = math.radians(DIVIDER_LEAN)

    def box(gname: str, half, pos, material: str, extra: str = "") -> None:
        geoms.append(
            f'<geom name="{gname}" type="box" size="{_fmt(half)}" pos="{_fmt(pos)}" material="{material}" {extra}/>'
        )

    def look(gname: str, mesh: str, pos, material: str, orient: str = "") -> None:
        geoms.append(
            f'<geom name="{gname}" type="mesh" mesh="{mesh}" pos="{_fmt(pos)}" material="{material}" {orient} {_LOOK}/>'
        )

    # the label holder's sloped face: from the lip top down and out to its foot
    foot_x, foot_z = -g.depth / 2 - HOLDER[0], HOLDER[1]
    face = math.hypot(HOLDER[0], g.lip_h - foot_z)
    tilt = math.degrees(math.atan2(HOLDER[0], g.lip_h - foot_z))  # from vertical, facing up and out
    normal = np.array([-math.cos(math.radians(tilt)), 0.0, math.sin(math.radians(tilt))])
    face_mid = np.array([(-g.depth / 2 + foot_x) / 2, 0.0, (g.lip_h + foot_z) / 2])
    holder = shapes.eased_slab(
        shapes.round_corners(
            np.array([[foot_x, foot_z], [-g.depth / 2, foot_z - 0.004], [-g.depth / 2, g.lip_h]]), 0.001, 2
        ),
        g.inner_w * 0.94,
        EASE,
    )
    _write_quad(asset_dir / "label.obj", g.inner_w * 0.42, face * 0.37)
    _write_quad(asset_dir / "window.obj", g.inner_w * 0.45, face * 0.44)
    _write_quad(asset_dir / "lid_label.obj", g.inner_w * 0.205, 0.0065)
    meshes += ['<mesh name="label" file="label.obj" inertia="shell"/>',
               '<mesh name="window" file="window.obj" inertia="shell"/>',
               '<mesh name="lid_label" file="lid_label.obj" inertia="shell"/>']  # fmt: skip
    for k in range(n):
        y = g.compartment_y(k)
        kind = g.kinds[k]
        # the floor's collision box: hidden (the drawn floor quads are what is seen)
        box(
            f"stock{k}", (g.inner_depth / 2, g.inner_w / 2, g.fill_h / 2), (0.0, y, g.fill_h / 2), "plastic",
            'friction="0.7 0.005 0.0001" group="3"',
        )  # fmt: skip
        front_floor = g.fill_h  # drawn on the hidden collision floor, so that a part rests on what is seen
        surfaces.save_map(asset_dir / f"tex_floor{k}.png", tex.compartment_floor(50 + k))
        _write_floor(asset_dir / f"floor{k}.obj", -hx_in, hx_in, g.inner_w / 2)
        meshes.append(f'<mesh name="floor{k}" file="floor{k}.obj" inertia="shell"/>')
        look(f"floor{k}", f"floor{k}", (0.0, y, front_floor), f"floor{k}")
        # translucent divider leaning back, from the floor to just under the side walls' top
        top = g.lip_h + (h - g.lip_h) * (DIVIDER_X + g.depth / 2) / g.depth - 0.005
        rise = top - front_floor
        centre = (DIVIDER_X + rise / 2 * math.tan(lean), y, front_floor + rise / 2)
        box(f"divider{k}", (0.0009, g.inner_w / 2 - 0.0003, rise / 2 / math.cos(lean)), centre, "clear_grey",
            f'euler="0 {DIVIDER_LEAN:.2f} 0" {_LOOK}')  # fmt: skip
        # Pairs of moulded channels let the separator slide into one of
        # three positions. Follow its rake, keeping the picking floor clear.
        for slot in (-DIVIDER_X, 0.0, DIVIDER_X):
            height = rise + (slot - DIVIDER_X) * (h - g.lip_h) / g.depth
            if height <= 0:
                continue
            rail = meshkit.rounded_box((0.0016, 0.0018, height / math.cos(lean)), 0.0006, 2)
            for side in (-1, 1):
                for offset in (-0.002, 0.002):
                    pos = (
                        slot + offset + height / 2 * math.tan(lean),
                        y + side * (g.inner_w / 2 - 0.0008),
                        front_floor + height / 2,
                    )
                    guides.add(shapes.placed(rail, shapes.rotation("y", DIVIDER_LEAN), pos))
        clips.add(
            meshkit.rounded_box((0.0036, g.inner_w - 0.001, 0.003), 0.001, 2),
            (DIVIDER_X + rise * math.tan(lean), y, top),
        )
        # A horizontal return at the foot of the rear pocket and the shallow
        # reinforcing bead above the stacking foot on the outside.
        ribs.add(meshkit.rounded_box((0.0025, g.inner_w, 0.004), 0.001, 2), (hx_in - 0.001, y, h - 0.031))
        guides.add(meshkit.rounded_box((0.004, g.inner_w, 0.009), 0.001, 2), (g.depth / 2 + 0.0016, y, 0.006))
        # sloped label holder on the front: grey frame, printed label, clear window over it
        shell.add(shapes.placed(holder, shapes.UPRIGHT_XZ, (0.0, y, 0.0)))
        surfaces.save_map(asset_dir / f"tex_label{k}.png", tex.bin_label(60 + k, kind))
        look(
            f"label{k}",
            "label",
            face_mid + normal * 0.0004 + np.array([0.0, y, 0.0]),
            f"label{k}",
            f'euler="0 {tilt:.2f} 0"',
        )
        look(
            f"window{k}",
            "window",
            face_mid + normal * 0.0012 + np.array([0.0, y, 0.0]),
            "clear",
            f'euler="0 {tilt:.2f} 0"',
        )
        # Clear window retaining rails are slightly proud of the paper.
        turn_face = shapes.rotation("y", tilt)
        for sign in (-1, 1):
            offset = turn_face @ np.array([-0.0012, y, sign * face * 0.415])
            clips.add(
                shapes.placed(
                    meshkit.rounded_box((0.0022, g.inner_w * 0.91, 0.002), 0.0007, 2), turn_face, face_mid + offset
                )
            )
        # Orange lid at the back with a grip bead and a hinged ticket pocket.
        lid_tilt, lid_h = 56.0, 0.030
        a = math.radians(lid_tilt)
        hinge = np.array([g.depth / 2 - 0.001, y, h + 0.002])
        lid_c = (
            hinge
            + np.array([math.sin(a), 0.0, math.cos(a)]) * lid_h / 2
            + np.array([-math.cos(a), 0.0, math.sin(a)]) * 0.0015
        )
        along, facing = np.array([math.sin(a), 0.0, math.cos(a)]), np.array([-math.cos(a), 0.0, math.sin(a)])
        turn = shapes.rotation("y", lid_tilt)
        lid_w = g.inner_w + 0.0016
        lids.add(shapes.placed(meshkit.rounded_box((0.003, lid_w, lid_h), 0.0012, 3), turn, lid_c))
        # a grip bead along the lid's free edge, on its back
        lids.add(
            shapes.placed(
                meshkit.rounded_box((0.0045, lid_w, 0.003), 0.0012, 3),
                turn,
                lid_c + along * (lid_h / 2 - 0.0015) - facing * 0.0022,
            )
        )
        strip = (
            lid_c
            + np.array([math.sin(a), 0.0, math.cos(a)]) * 0.007
            + np.array([-math.cos(a), 0.0, math.sin(a)]) * 0.0017
        )
        look(f"lid_label{k}", "lid_label", strip, "lid_label", f'euler="0 {lid_tilt:.1f} 0"')
        # hinge: three knuckles on a pin
        lids.add(meshkit.cylinder(0.0016, g.inner_w, 12), hinge, "y")
        for offset in (-0.34, 0.0, 0.34):
            lids.add(
                meshkit.cylinder(0.0032, g.inner_w * 0.27, 16, 0.0006), hinge + (0.0, offset * g.inner_w, 0.0), "y"
            )
        # The cover drops inside the back wall from a frosted top rail.
        # Its release tab is offset to the operator's left, as in the head camera.
        cover_h = 0.022
        cover_x = hx_in - 0.002
        cover_w = g.inner_w - 0.004
        box(f"cover{k}", (0.0008, cover_w / 2, cover_h / 2), (cover_x, y, h - cover_h / 2), "clear", _LOOK)
        clips.add(meshkit.rounded_box((0.0055, cover_w, 0.004), 0.0014, 3), (cover_x, y, h))
        clips.add(
            meshkit.rounded_box((0.0025, 0.012, 0.011), 0.001, 2),
            (cover_x - 0.0017, y + g.inner_w * 0.18, h - cover_h + 0.002),
        )
        for sign in (-1, 1):
            clips.add(
                meshkit.rounded_box((0.002, 0.002, cover_h), 0.0006, 2),
                (cover_x, y + sign * (cover_w / 2 - 0.001), h - cover_h / 2),
            )
            # A pair of raised perimeter flanges stiffens the back of the lid.
            lids.add(
                shapes.placed(
                    meshkit.rounded_box((0.002, 0.0025, lid_h - 0.005), 0.0007, 2),
                    turn,
                    lid_c - facing * 0.002 + (0, sign * (lid_w / 2 - 0.002), 0),
                )
            )
    # back wall and the low front lip
    # (collision boxes, hidden; the shell mesh below draws them with eased rims)
    box(
        "back", (w / 2, g.width / 2, h / 2), (g.depth / 2 - w / 2, 0.0, h / 2), "plastic",
        'friction="0.5 0.005 0.0001" group="3"',
    )  # fmt: skip
    box(
        "lip", (w / 2, g.width / 2, g.lip_h / 2), (-g.depth / 2 + w / 2, 0.0, g.lip_h / 2), "plastic",
        'friction="0.5 0.005 0.0001" group="3"',
    )  # fmt: skip
    for height, x in ((h, g.depth / 2 - w / 2), (g.lip_h, -g.depth / 2 + w / 2)):
        panel = np.array([[-g.width / 2, 0.0], [g.width / 2, 0.0], [g.width / 2, height], [-g.width / 2, height]])
        shell.add(
            shapes.placed(
                shapes.eased_slab(shapes.round_corners(panel, (0, 0, w, w), 3), w, EASE), shapes.UPRIGHT_YZ, (x, 0, 0)
            )
        )
    # side walls and dividers: trapezoids, high at the back and low at the front lip
    polygon = np.array([[-g.depth / 2, 0.0], [g.depth / 2, 0.0], [g.depth / 2, h], [-g.depth / 2, g.lip_h]])
    tslot.write_prism(asset_dir / "wall.obj", polygon, w)
    meshes.append('<mesh name="wall" file="wall.obj"/>')
    for i in range(n + 1):
        y = -g.width / 2 + w / 2 + i * g.pitch
        geoms.append(
            f'<geom name="wall{i}" type="mesh" mesh="wall" pos="0 {y:.5f} 0" quat="{_RX90}" material="plastic_flat" '
            'friction="0.5 0.005 0.0001" group="3"/>'
        )
        # drawn: the same trapezoid with its two top corners rounded and its rims eased
        shell.add(
            shapes.placed(
                shapes.eased_slab(shapes.round_corners(polygon, (0, 0, CORNER[0], CORNER[1]), 4), w, EASE),
                shapes.UPRIGHT_XZ,
                (0.0, y, 0.0),
            )
        )
    # lighter moulded beads along the tops of the walls, the lip and the back (visual), a little proud of them
    slope = math.atan2(h - g.lip_h, g.depth)
    edge = math.hypot(g.depth, h - g.lip_h)
    up = np.array([-math.sin(slope), 0.0, math.cos(slope)])
    bead = (w + 0.0014, 0.0030)  # width and height of a bead's section
    for i in range(n + 1):
        y = -g.width / 2 + w / 2 + i * g.pitch
        c = np.array([0.0, y, (g.lip_h + h) / 2]) - up * (bead[1] / 2 - BEAD_PROUD)
        # Paired rails at the joins between adjacent bins leave a narrow reveal.
        offsets = (0.0,) if i in (0, n) else (-0.00155, 0.00155)
        width = bead[0] if len(offsets) == 1 else 0.0024
        for dy in offsets:
            rim.add(
                shapes.placed(
                    meshkit.rounded_box((edge - 2 * max(CORNER), width, bead[1]), 0.001, 3),
                    shapes.rotation("y", -math.degrees(slope)),
                    c + (0, dy, 0),
                )
            )
    for x, top in ((-g.depth / 2 + w / 2, g.lip_h), (g.depth / 2 - w / 2, h)):
        rim.add(
            meshkit.rounded_box((bead[0], g.width - 4 * w, bead[1]), 0.0012, 3),
            (x, 0.0, top - bead[1] / 2 + BEAD_PROUD),
        )
    # stiffening ribs on the outside of the back wall and of the two outer side walls (visual), with rounded edges
    for k in range(n):
        y = g.compartment_y(k)
        for offset in (-0.47, -0.31, 0.31, 0.47):
            ribs.add(
                meshkit.rounded_box((0.0038, 0.0032, h - 0.018), 0.0009, 2),
                (g.depth / 2 + 0.0015, y + g.inner_w * offset, h / 2 + 0.002),
            )
        for z in (h - 0.009, h - 0.021):
            guides.add(meshkit.rounded_box((0.004, g.inner_w, 0.004), 0.001, 2), (g.depth / 2 + 0.002, y, z))
        # Circular tool witness in the centre of each rear panel.
        ribs.add(meshkit.cylinder(0.007, 0.0009, 24, 0.0002), (g.depth / 2 + 0.0004, y, h / 2), "x")
        rim.add(meshkit.cylinder(0.0057, 0.001, 24, 0.0002), (g.depth / 2 + 0.0005, y, h / 2), "x")
    for sign in (1.0, -1.0):
        guides.add(meshkit.rounded_box((g.depth, 0.004, 0.009), 0.001, 2), (0, sign * (g.width / 2 + 0.0016), 0.006))
        for i in range(8):
            x = -g.depth / 2 + 0.020 + i * (g.depth - 0.040) / 7
            top = g.lip_h + (h - g.lip_h) * (x + g.depth / 2) / g.depth - 0.016  # follow the sloping wall
            ribs.add(
                meshkit.rounded_box((0.0032, 0.0024, top - 0.013), 0.0009, 2),
                (x, sign * (g.width / 2 + 0.0008), top / 2 + 0.004),
            )
    for mesh_name, mesh, material in (
        ("shell", shell, "plastic_flat"),
        ("rim", rim, "plastic_rim"),
        ("ribs", ribs, "plastic_rib"),
        ("lids", lids, "orange"),
        ("guides", guides, "guide"),
        ("clips", clips, "frosted"),
    ):
        mesh.write(asset_dir / f"{mesh_name}.obj")
        meshes.append(f'<mesh name="{mesh_name}" file="{mesh_name}.obj" inertia="shell"/>')
        geoms.append(f'<geom name="{mesh_name}" type="mesh" mesh="{mesh_name}" material="{material}" {_LOOK}/>')
    newline = "\n"
    tex_assets = [
        '<texture name="t_plastic" type="cube" file="tex_plastic.png"/>',
        '<material name="plastic" texture="t_plastic" specular="0.3" shininess="0.35"/>',
        '<texture name="t_orange" type="cube" file="tex_orange.png"/>',
        '<material name="orange" texture="t_orange" specular="0.3" shininess="0.3"/>',
        '<material name="plastic_flat" rgba="0.32 0.355 0.38 1" specular="0.3" shininess="0.35"/>',
        '<material name="plastic_rim" rgba="0.41 0.455 0.49 1" specular="0.4" shininess="0.4"/>',
        '<material name="plastic_rib" rgba="0.23 0.265 0.29 1" specular="0.3" shininess="0.35"/>',
        '<material name="guide" rgba="0.19 0.215 0.235 1" specular="0.25" shininess="0.3"/>',
        '<material name="frosted" rgba="0.78 0.86 0.92 0.84" specular="0.6" shininess="0.45"/>',
        '<material name="clear_grey" rgba="0.74 0.84 0.88 0.69" specular="0.6" shininess="0.7"/>',
        '<material name="clear" rgba="0.81 0.89 0.94 0.23" specular="0.9" shininess="0.9"/>',
        '<texture name="t_lid_label" type="2d" file="tex_lid_label.png"/>',
        '<material name="lid_label" texture="t_lid_label" specular="0.1" shininess="0.1"/>',
    ]
    for k in range(n):
        tex_assets += [
            f'<texture name="t_floor{k}" type="2d" file="tex_floor{k}.png"/>',
            f'<material name="floor{k}" texture="t_floor{k}" specular="0.2" shininess="0.3"/>',
            f'<texture name="t_label{k}" type="2d" file="tex_label{k}.png"/>',
            f'<material name="label{k}" texture="t_label{k}" specular="0.25" shininess="0.5"/>',
        ]
    xml = f"""<mujoco model="{name}">
  <compiler meshdir="." texturedir="."/>
  <default><geom density="400" friction="0.5 0.005 0.0001"/></default>
  <asset>
{newline.join("    " + a for a in tex_assets + meshes)}
  </asset>
  <worldbody>
    <body name="bin">
{newline.join("      " + x for x in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_bin_asset(g: BinGeom, directory: Path) -> None:
    bin_mjcf(directory, g).rename(directory / "model.xml")


def bin_asset(g: BinGeom, *, model_dir: str = "fixtures/sorting_bin/v0") -> Path:
    parameters = bin_parameters(g)
    return resolve_model(model_dir, parameters, lambda d: build_bin_asset(g, d))
