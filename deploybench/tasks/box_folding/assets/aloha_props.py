"""Visual-only workshop background for the ALOHA-style box-folding cell, built from primitives by code.

What the workshop behind the bench holds, drawn generically (artistic, not measured; no brand, text or
logo): a stack of three ribbed steel drums, a black structural column and a
steel rack with a thick maple worktop on top, sealed kraft cartons on its lower shelf and a few tools on
top.  The layout and proportions follow a VIGA reconstruction trial (gpt-6-luna, 6 rounds; its Blender script
was only a layout reference) and are re-implemented here in NumPy: no Blender at build or run time.

Frame: metres, origin on the floor under the middle of the rack, ``+x`` to the right as seen from the
front camera, ``+y`` away from it, ``+z`` up.  ``workshop_parts(scale)`` returns :class:`Part` objects
(one triangle mesh per material); ``write_workshop_props(directory)`` writes one OBJ per part plus the
textures and returns the list of specs (``name``, ``obj``, ``texture`` or ``rgba``) for MJCF assets.
All faces are flat (own vertices per face) so edges stay sharp; UVs are planar, one texture repeat per
``tile`` metres of the face.  Use the meshes as ``contype=0 conaffinity=0 density=0`` visual geoms.
"""

from __future__ import annotations

import math
from pathlib import Path

from deploybench.tasks.box_folding.assets import aloha_surfaces
from deploybench.tasks.common.assets.parts import Part, write_obj


def _closed_carton(part: Part, tape: Part, centre, size, yaw: float = 0.0) -> None:
    """Closed carton with eased edges and a strip of tape over the seam of its top flaps and down both ends."""
    cx, cy, cz = centre
    w, d, h = size
    part.box(centre, size, rot=(0, 0, yaw), bevel=0.004)
    part_tape = min(0.048, d * 0.35)
    c, s_ = math.cos(yaw), math.sin(yaw)
    tape.box((cx, cy, cz + h / 2 + 0.0006), (w + 0.002, part_tape, 0.0012), rot=(0, 0, yaw))
    for e in (-1, 1):
        at = (cx + e * (w / 2 + 0.0006) * c, cy + e * (w / 2 + 0.0006) * s_, cz + h / 2 - 0.03)
        tape.box(at, (0.0012, part_tape, 0.06), rot=(0, 0, yaw))


def _tote(part: Part, centre, size) -> None:
    """Plastic storage bin: a body with eased edges, a wider rim around its open top and a dark inside."""
    cx, cy, cz = centre
    w, d, h = size
    part.box((cx, cy, cz - 0.004), (w, d, h - 0.008), bevel=0.006)
    part.box((cx, cy, cz + h / 2 - 0.006), (w + 0.012, d + 0.012, 0.012), bevel=0.004)
    part.box((cx, cy - d / 2 - 0.004, cz - h * 0.05), (w * 0.34, 0.006, h * 0.3), bevel=0.002)  # label holder


def _drum(part: Part, cx: float, cy: float, z: float, radius: float = 0.38, height: float = 0.78) -> None:
    """Steel drum centred at height ``z``: body, two rolled ribs, chime rings at both ends and a recessed lid."""
    part.cylinder((cx, cy, z), radius, height, 40)
    for dz in (-0.32, 0.32):
        part.ring((cx, cy, z + dz * height), radius - 0.007, 0.03 * radius / 0.38, n=40, m=6)
    for end in (-1, 1):
        part.ring((cx, cy, z + end * height / 2), radius, 0.012 * radius / 0.38, n=40, m=6)
    part.cylinder((cx, cy, z + height / 2 - 0.012), radius * 0.2, 0.03, 14)  # bung


def workshop_parts(scale: float = 1.0) -> list[Part]:
    """The workshop props, one :class:`Part` per material (``scale`` multiplies every length)."""
    steel = Part("steel", texture="painted_steel", rgba=(0.42, 0.43, 0.43, 1), tile=0.6)
    drum = Part("drums", rgba=(0.42, 0.40, 0.35, 1))  # warm grey-brown, as the drums in the footage read
    dark = Part("dark_iron", rgba=(0.12, 0.13, 0.12, 1))
    wood = Part("maple_top", texture="maple", rgba=(0.85, 0.66, 0.40, 1), tile=1.8)
    kraft = Part("cartons", texture="kraft_outer", rgba=(0.72, 0.56, 0.36, 1), tile=0.5)
    tape = Part("carton_tape", rgba=(0.60, 0.45, 0.28, 1))
    red = Part("tool_red", rgba=(0.65, 0.04, 0.04, 1))
    black = Part("tool_black", rgba=(0.04, 0.04, 0.04, 1))
    yellow = Part("tool_yellow", rgba=(0.80, 0.58, 0.04, 1))

    dark.box((-1.32, 0.62, 1.55), (0.12, 0.34, 3.1), bevel=0.01)  # structural column behind the drums
    for x in (-0.18, 1.85):  # rack uprights with perforation rails
        steel.box((x, 0.08, 1.48), (0.11, 0.16, 2.96), bevel=0.008)
        for z in (0.18, 1.02, 2.48, 2.92):
            dark.box((x, 0.0, z), (0.13, 0.09, 0.035), bevel=0.004)
        for k in range(18):  # a row of slots on the upright's face, as on boltless shelving
            dark.box((x, -0.0005, 0.35 + k * 0.14), (0.022, 0.003, 0.05), bevel=0.001)
    for z in (0.23, 1.06, 2.51):  # beams (the middle ones flush with the lower shelf)
        steel.box((0.835, -0.015, z), (2.08, 0.14, 0.12), bevel=0.008)
        steel.box((0.835, 0.22, z), (2.08, 0.12, 0.12), bevel=0.008)
    steel.box((0.835, 0.11, 1.06), (2.04, 0.68, 0.12), bevel=0.006)  # lower steel shelf
    wood.box((0.835, 0.10, 2.56), (2.12, 0.78, 0.11), bevel=0.012)  # thick maple worktop
    for i in range(3):  # three stacked ribbed drums
        _drum(drum, -1.67, 0.03, 0.49 + i * 0.82)
    _closed_carton(kraft, tape, (0.37, 0.12, 1.36), (0.64, 0.48, 0.48))
    _closed_carton(kraft, tape, (1.34, 0.14, 1.34), (0.57, 0.45, 0.44))
    yellow.box((0.38, 0.02, 2.675), (0.36, 0.26, 0.12), bevel=0.012)  # tools on the worktop
    yellow.box((0.38, 0.02, 2.745), (0.20, 0.04, 0.03), bevel=0.008)  # the case's handle
    dark.box((1.12, 0.04, 2.66), (0.42, 0.10, 0.09), bevel=0.01)
    red.box((1.60, 0.03, 2.67), (0.22, 0.12, 0.11), bevel=0.012)
    black.cylinder((0.88, 0.02, 2.785), 0.035, 0.34, 20)
    parts = [steel, drum, dark, wood, kraft, tape, red, black, yellow]
    return [p.scaled(scale) if scale != 1.0 else p for p in parts]


def write_workshop_props(directory: Path, scale: float = 1.0) -> list[dict]:
    """Write ``aloha_<part>.obj`` for each part and the textures; return ``[{name, obj, texture, rgba}]``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    textures = aloha_surfaces.write_aloha_textures(directory)
    specs = []
    for part in workshop_parts(scale):
        obj = write_obj(directory / f"aloha_{part.name}.obj", part)
        specs.append({"name": part.name, "obj": obj, "texture": textures.get(part.texture), "rgba": part.rgba})
    return specs
