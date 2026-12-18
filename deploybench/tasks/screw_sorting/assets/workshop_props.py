"""Props of the workshop room around the screw-sorting bench, drawn by code (visual only: nothing collides).

Two runs of pallet racking along the walls (uprights on foot plates, braced side frames, beams, decks) holding
taped cartons and a few plastic totes, and a wooden pallet with a stack of cartons. Everything has eased edges
(``tasks.common.assets.parts.Part.box(bevel=...)``) and is written as one mesh per material. Appearance is artistic, not
measured and not copied; no text, logo or brand.

Frame: the room's (z = 0 on the floor, +x towards the work area). ``workshop_props`` is the layout, one
:class:`Prop` per box with the name of the thing it belongs to; ``prop_bounds`` gives the axis-aligned bounds a
test uses to check that no thing runs through another, through a wall or through the work cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deploybench.tasks.common.assets.fixtures.room import STANDARD_ROOM, RoomSpec
from deploybench.tasks.common.assets.parts import Part, write_obj
from deploybench.tasks.screw_sorting.assets import sorting_shapes as shapes

POST = 0.06  # m: side of a rack upright
RACK_DEPTH = 0.5
RACK_HEIGHT = 2.4
RACK_LEVELS = 4
WALL_GAP = 0.04  # m between a rack and the wall behind it
POST_CLEAR = 0.07  # m: nothing stands on a deck closer than this to an upright's centre line
PALLET = (1.0, 1.0, 0.14)
MATERIALS = {  # name -> (rgba, specular, shininess, metres per texture repeat or None)
    "post": ((0.22, 0.27, 0.36, 1), 0.4, 0.4, None),
    "beam": ((0.82, 0.42, 0.08, 1), 0.4, 0.4, None),
    "deck": ((0.60, 0.62, 0.63, 1), 0.4, 0.3, None),
    "carton": ((0.72, 0.56, 0.36, 1), 0.05, 0.1, 0.45),
    "tape": ((0.78, 0.68, 0.48, 1), 0.5, 0.6, None),
    "tote": ((0.20, 0.32, 0.50, 1), 0.35, 0.4, None),
    "wood": ((0.72, 0.60, 0.43, 1), 0.03, 0.05, None),
}


@dataclass(frozen=True)
class Prop:
    """One drawn box: the thing it is part of, its material, centre, full size, Euler turn (rad) and edge bevel."""

    thing: str
    material: str
    centre: tuple[float, float, float]
    size: tuple[float, float, float]
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bevel: float = 0.0


def _carton(props: list[Prop], thing: str, centre, size, tape_along: int, top_tape: bool = True) -> None:
    """A closed carton with eased edges and tape over its top seam and down both ends (``tape_along``: 0 = x).
    The tape stands a fraction of a millimetre proud; a carton with another on top has none on its top."""
    props.append(Prop(thing, "carton", tuple(centre), tuple(size), bevel=0.004))
    across = 1 - tape_along
    width = min(0.05, 0.4 * size[across])
    top = [0.0, 0.0, 0.0012]
    top[tape_along], top[across] = size[tape_along], width
    if top_tape:
        props.append(Prop(thing, "tape", (centre[0], centre[1], centre[2] + size[2] / 2 - 0.0004), tuple(top)))
    for end in (-1, 1):
        flap = [0.0, 0.0, 0.06]
        flap[tape_along], flap[across] = 0.0012, width
        at = list(centre)
        at[tape_along] += end * (size[tape_along] / 2 - 0.0004)
        at[2] += size[2] / 2 - 0.032
        props.append(Prop(thing, "tape", tuple(at), tuple(flap)))


def _tote(props: list[Prop], thing: str, centre, size) -> None:
    """A plastic tote: a body with eased edges standing inside a wider rim round its top."""
    rim = 0.014
    body = (size[0] - 0.012, size[1] - 0.012, size[2] - rim)
    props.append(Prop(thing, "tote", (centre[0], centre[1], centre[2] - rim / 2), body, bevel=0.008))
    top = (centre[0], centre[1], centre[2] + size[2] / 2 - rim / 2)
    props.append(Prop(thing, "tote", top, (size[0], size[1], rim), bevel=0.003))


def _rack(props: list[Prop], rng: np.random.Generator, tag: str, origin, along: str, length: float, sgn: int) -> None:
    """A run of racking from ``origin`` along ``along`` ("x" or "y"); its depth grows towards ``sgn`` on the other
    horizontal axis. Things: ``<tag>`` (the steel) and ``<tag>_item...`` (what stands on the decks)."""
    ox, oy = origin
    depth, h = RACK_DEPTH, RACK_HEIGHT
    n_bays = max(1, round(length / 0.9))
    bay = length / n_bays

    def at(a: float, d: float, z: float) -> tuple[float, float, float]:
        return (ox + a, oy + sgn * d, z) if along == "x" else (ox + sgn * d, oy + a, z)

    def size(a: float, d: float, z: float) -> tuple[float, float, float]:
        return (a, d, z) if along == "x" else (d, a, z)

    span = depth - POST
    nodes = np.linspace(0.15, h - 0.12, 5)
    for i in range(n_bays + 1):
        for d in (POST / 2, depth - POST / 2):
            props.append(Prop(tag, "post", at(i * bay, d, h / 2 + 0.003), size(POST, POST, h - 0.006), bevel=0.005))
            props.append(Prop(tag, "deck", at(i * bay, d, 0.003), size(0.10, 0.10, 0.006), bevel=0.001))
        for z in (nodes[0], nodes[-1]):  # the side frame: two horizontals and a zig-zag of diagonals
            props.append(Prop(tag, "post", at(i * bay, depth / 2, z), size(0.02, span, 0.03), bevel=0.002))
        for k in range(len(nodes) - 1):
            dz = nodes[k + 1] - nodes[k]
            run = span if k % 2 == 0 else -span
            angle = math.atan2(dz, sgn * run)
            long = math.hypot(span, dz) - 0.03
            centre = at(i * bay, depth / 2, (nodes[k] + nodes[k + 1]) / 2)
            if along == "x":  # the brace lies in the y-z plane
                props.append(Prop(tag, "post", centre, (0.02, long, 0.02), rot=(angle, 0.0, 0.0), bevel=0.002))
            else:  # in the x-z plane
                props.append(Prop(tag, "post", centre, (long, 0.02, 0.02), rot=(0.0, -angle, 0.0), bevel=0.002))
    for lv in range(RACK_LEVELS):
        z = 0.25 + lv * (h - 0.3) / RACK_LEVELS
        for d in (POST / 2, depth - POST / 2):
            props.append(Prop(tag, "beam", at(length / 2, d, z), size(length, 0.05, 0.10), bevel=0.005))
        props.append(
            Prop(
                tag, "deck", at(length / 2, depth / 2, z + 0.058), size(length - 0.02, depth - 0.02, 0.016), bevel=0.002
            )
        )
        base = z + 0.066
        for b in range(n_bays):
            a = b * bay + POST_CLEAR
            while True:
                wdt, hgt = float(rng.uniform(0.2, 0.34)), float(rng.uniform(0.14, 0.28))
                dpt = float(rng.uniform(0.28, 0.4))
                shift = float(rng.uniform(-0.03, 0.03))
                is_tote = rng.random() < 0.22
                if a + wdt > (b + 1) * bay - POST_CLEAR:
                    break
                thing = f"{tag}_item{lv}_{b}_{int(a * 100)}"
                centre = at(a + wdt / 2, depth / 2 + shift, base + hgt / 2)
                if is_tote:
                    _tote(props, thing, centre, size(wdt, dpt, hgt))
                else:
                    _carton(props, thing, centre, size(wdt, dpt, hgt), tape_along=1 if along == "x" else 0)
                a += wdt + float(rng.uniform(0.03, 0.08))


def _pallet(props: list[Prop], centre_xy) -> None:
    """A wooden pallet: three bottom boards, nine blocks, three stringers and five deck boards."""
    px, py = centre_xy
    w, d, _ = PALLET
    for off in (-0.45, 0.0, 0.45):
        props.append(Prop("pallet", "wood", (px, py + off, 0.011), (w, 0.10, 0.022), bevel=0.003))
        props.append(Prop("pallet", "wood", (px + off, py, 0.110), (0.10, d, 0.020), bevel=0.003))
        for off2 in (-0.45, 0.0, 0.45):
            props.append(Prop("pallet", "wood", (px + off2, py + off, 0.061), (0.10, 0.10, 0.078), bevel=0.004))
    for off in np.linspace(-0.43, 0.43, 5):
        props.append(Prop("pallet", "wood", (px, py + float(off), 0.130), (w, 0.14, 0.020), bevel=0.003))


def workshop_props(room: RoomSpec = STANDARD_ROOM) -> list[Prop]:
    """Every drawn box of the workshop's props, in the room's frame."""
    rng = np.random.default_rng(11)
    props: list[Prop] = []
    # racking along the back wall (x_min) and the +y wall, inside the room, clear of the work area
    _rack(props, rng, "rb", (room.x_min + WALL_GAP, -2.2), "y", 4.4, 1)
    _rack(props, rng, "rl", (-1.6, room.y_half - WALL_GAP), "x", 4.0, -1)
    # a pallet with a stack of cartons near the front wall, on the -y side
    px, py = room.x_max - 0.8, -room.y_half + 0.9
    _pallet(props, (px, py))
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                centre = (px - 0.23 + 0.46 * ix, py - 0.23 + 0.46 * iy, PALLET[2] + 0.1 + 0.2 * iz)
                _carton(
                    props,
                    f"stack{ix}{iy}{iz}",
                    centre,
                    (0.44, 0.44, 0.2),
                    tape_along=(ix + iy + iz) % 2,
                    top_tape=iz == 1,
                )
    return props


def prop_bounds(props: list[Prop]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(thing, low corner, high corner) of every prop box, turned boxes by their axis-aligned hull."""
    out = []
    for p in props:
        turn = np.eye(3)
        for axis, angle in zip("xyz", p.rot, strict=True):
            turn = shapes.rotation(axis, math.degrees(angle)) @ turn
        reach = np.abs(turn) @ (np.asarray(p.size) / 2)
        centre = np.asarray(p.centre)
        out.append((p.thing, centre - reach, centre + reach))
    return out


def write_workshop_props(directory: Path, room: RoomSpec = STANDARD_ROOM) -> list[str]:
    """Write ``props_<material>.obj`` for each material that is used; return the materials, in a fixed order."""
    parts = {name: Part(name, tile=spec[3] or 0.5) for name, spec in MATERIALS.items()}
    for p in workshop_props(room):
        parts[p.material].box(p.centre, p.size, rot=p.rot, bevel=p.bevel)
    used = [name for name, part in parts.items() if part.faces]
    for name in used:
        write_obj(directory / f"props_{name}.obj", parts[name])
    return used
