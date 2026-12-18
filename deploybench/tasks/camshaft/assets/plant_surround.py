"""Surroundings of the camshaft work cell, drawn by code: a machining hall around the line.

After the setting of the source clip (artistic, not measured; nothing is sampled from the footage and
no text, logo or brand appears): a dark grey concrete floor with blue-and-white dashed lines around the
cell and along the aisle, yellow bollards, tall steel shelving with single bins and a few crates along
the back and one side, white rolled-section columns on base plates along the walls, a white-grey
machine enclosure and control cabinets against the walls.

Only the four wall slabs are boxes. Everything else is a drawn mesh per material (``plant_look``):
columns with the fillets of a rolled section and anchor nuts, sheet-metal bodies with rounded edges,
doors standing proud with hinges, handles, louvres, blank screens or windows, shelving of uprights,
beams and decks, bollards with a bolted flange. Nothing stands in or through anything else, and the
floor lines pass under nothing: ``hall_layout`` gives the bounding box of every thing and the lines,
and a test checks them.

Appearance only: every geom is ``contype = conaffinity = 0``, so the hall never touches the physics.
The frame is the world translated to the floor under the robot station (z = 0 on the floor). The
floor texture covers the 12 x 12 m floor plane of the scene once (``floor_plant.png``); the scene
builder points the floor material at it. It exists so that renders and vision policies see a plant,
not a void.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.camshaft.assets import plant_look
from deploybench.tasks.camshaft.assets.plant_look import Look, rot
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.room import STANDARD_ROOM, RoomSpec, wall_slabs
from deploybench.tasks.common.assets.fixtures.surfaces import noise as _noise

DESIGN = "hall-3"
FLOOR_EXTENT = 12.0  # m: the floor plane of the scene is 2 x 6 m a side
FLOOR_PX = 1024


@dataclass(frozen=True)
class SurroundGeom:
    wall_back: float = STANDARD_ROOM.x_min  # world x of the wall behind the robot
    wall_front: float = STANDARD_ROOM.x_max
    wall_side: float = STANDARD_ROOM.y_half  # |y| of the side walls
    wall_height: float = STANDARD_ROOM.height
    cell_x: tuple[float, float] = (-0.55, 1.35)  # the dashed line around the cell (world x)
    cell_y: tuple[float, float] = (-1.45, 1.45)
    aisle_x: tuple[float, float] = (-1.40, 2.15)  # the aisle's outer line on the two sides of the cell ...
    aisle_y: float = 1.85  # ... and across its downstream end; the aisle's fourth side is the cell's line


def surround_parameters(geom: SurroundGeom) -> dict:
    return {**asdict(geom), "design": DESIGN}


# --------------------------------------------------------------------------- painted maps


def _save_rgba(path: Path, img: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray((np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)).save(path, optimize=True)


def floor_map(geom: SurroundGeom, seed: int = 71) -> np.ndarray:
    """Concrete hall floor seen from above: dark grey, trowel mottling, saw-cut joints, oil stains and tyre streaks,
    blue-and-white dashed walkway lines. Image row = world y (+y first row), column = world x."""
    rng = np.random.default_rng(seed)
    n = FLOOR_PX
    px = FLOOR_EXTENT / n
    xs = -FLOOR_EXTENT / 2 + (np.arange(n) + 0.5) * px
    ys = FLOOR_EXTENT / 2 - (np.arange(n) + 0.5) * px
    x, y = np.meshgrid(xs, ys)
    img = np.ones((n, n, 3)) * np.array((0.30, 0.305, 0.31))
    img *= (1 + 0.07 * _noise(rng, (n, n), (5, 5)) + 0.05 * _noise(rng, (n, n), (36, 36)))[..., None]
    img *= (1 + 0.03 * _noise(rng, (n, n), (160, 160)))[..., None]
    for k in np.arange(-6.0, 6.01, 4.0):  # saw-cut joints every 4 m
        for coord in (x, y):
            img *= (1 - 0.30 * np.exp(-(((coord - k) / 0.008) ** 2)))[..., None]
    for _ in range(30):  # oil stains
        c = rng.uniform(-5.0, 5.0, 2)
        r = rng.uniform(0.1, 0.45)
        d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2)
        k = np.exp(-((d / r) ** 2)) * rng.uniform(0.15, 0.45)
        img = img * (1 - k[..., None]) + np.array((0.10, 0.10, 0.09)) * k[..., None]
    for _ in range(10):  # tyre streaks of the trolleys
        a = rng.uniform(0, math.pi)
        c = rng.uniform(-4, 4, 2)
        d = np.abs((x - c[0]) * math.sin(a) - (y - c[1]) * math.cos(a))
        along = ((x - c[0]) * math.cos(a) + (y - c[1]) * math.sin(a)) / rng.uniform(1.5, 4.0)
        img *= (1 - np.exp(-((d / 0.04) ** 2)) * np.exp(-(along**2)) * 0.22)[..., None]
    # dashed lines (blue and white segments): around the cell and along the aisle (``floor_lines``)
    seg = 0.16

    def dashed(coord_along, mask):
        phase = np.floor(coord_along / seg).astype(int) % 2
        blue = np.array((0.10, 0.30, 0.68))
        white = np.array((0.86, 0.87, 0.86))
        col = np.where(phase[..., None] == 0, blue, white) * (1 + 0.05 * _noise(rng, (n, n), (70, 70)))[..., None]
        return np.where(mask[..., None], col, img)

    for lx0, lx1, ly0, ly1 in floor_lines(geom):
        along = x if lx1 - lx0 > ly1 - ly0 else y
        img = dashed(along, (x > lx0) & (x < lx1) & (y > ly0) & (y < ly1))
    img *= (1 - 0.25 * np.clip((np.maximum(np.abs(x), np.abs(y)) - 4.6) / 1.4, 0, 1))[..., None]
    return np.clip(img, 0.0, 1.0)


def wall_map(seed: int = 72) -> np.ndarray:
    """Hall wall: light grey cladding panels above a darker dado, panel joints, grime towards the floor."""
    rng = np.random.default_rng(seed)
    h, w = 512, 1024
    v = np.linspace(0, 1, h)[:, None] * np.ones((1, w))  # 0 top, 1 bottom
    u = np.ones((h, 1)) * np.linspace(0, 1, w)[None, :]
    img = np.ones((h, w, 3)) * np.array((0.70, 0.71, 0.70))
    img = np.where((v > 0.78)[..., None], np.array((0.45, 0.47, 0.48)), img)
    img *= (1 + 0.04 * _noise(rng, (h, w), (8, 16)) + 0.03 * _noise(rng, (h, w), (64, 128)))[..., None]
    img *= (1 - 0.30 * np.clip((v - 0.85) / 0.15, 0, 1) ** 2)[..., None]
    for k in range(1, 8):
        img *= (1 - 0.25 * np.exp(-(((u - k / 8) / 0.0015) ** 2)))[..., None]
    for k in (0.25, 0.5):
        img *= (1 - 0.18 * np.exp(-(((v - k) / 0.002) ** 2)))[..., None]
    return np.clip(img, 0.0, 1.0)


# --------------------------------------------------------------------------- what stands in the hall
#
# Everything but the four wall slabs is drawn as meshes, one per material (``plant_look``): rolled sections,
# rounded sheet-metal bodies, doors with hinges and handles, single bins. While drawing, the bounding box of each
# thing (a column, a cabinet, one bin, one shelf upright ...) is recorded, so that a test can check that no two
# things run through each other (``hall_layout``).

# material -> (rgba, specular, shininess); "paint" also carries a map (see ``build_surround_asset``)
MATERIALS = {
    "paint": ((1.0, 1.0, 1.0, 1.0), 0.2, 0.3),
    "column": ((0.86, 0.87, 0.86, 1.0), 0.2, 0.25),
    "galv": ((0.62, 0.64, 0.65, 1.0), 0.45, 0.5),
    "dark": ((0.16, 0.16, 0.17, 1.0), 0.1, 0.2),
    "handle": ((0.22, 0.23, 0.24, 1.0), 0.4, 0.5),
    "glass": ((0.10, 0.14, 0.17, 1.0), 0.9, 0.9),
    "rack_blue": ((0.20, 0.33, 0.56, 1.0), 0.25, 0.3),
    "bin_blue": ((0.14, 0.30, 0.62, 1.0), 0.3, 0.4),
    "bin_grey": ((0.50, 0.52, 0.54, 1.0), 0.3, 0.4),
    "label": ((0.86, 0.86, 0.83, 1.0), 0.05, 0.1),
    "yellow": ((0.92, 0.73, 0.05, 1.0), 0.35, 0.4),
    "black": ((0.07, 0.07, 0.08, 1.0), 0.2, 0.3),
    "lamp_red": ((0.75, 0.10, 0.08, 1.0), 0.6, 0.7),
    "lamp_amber": ((0.90, 0.55, 0.05, 1.0), 0.6, 0.7),
    "lamp_green": ((0.10, 0.60, 0.20, 1.0), 0.6, 0.7),
}
PAINT_TILE = 0.8  # m: one repeat of the enclosure paint map
LINE_HALF = 0.035  # m: half width of a floor line
COLUMN_IN = 0.14  # m from a wall's inner face to the axis of a column on it
SHELF_DEPTH = 0.5  # m
SHELF_LEVELS = (0.15, 0.62, 1.09, 1.56, 2.03)  # m: deck tops
SHELF_HEIGHT = 2.6


def floor_lines(geom: SurroundGeom) -> list[tuple[float, float, float, float]]:
    """The dashed floor lines as rectangles (x0, x1, y0, y1): the cell's boundary and the aisle around three of
    its sides (the fourth side of the aisle is the cell's own line). They pass under nothing that stands on the
    floor (a test checks it)."""
    h = LINE_HALF
    (cx0, cx1), (cy0, cy1) = geom.cell_x, geom.cell_y
    (ax0, ax1), ay1 = geom.aisle_x, geom.aisle_y
    lines = [(xc - h, xc + h, cy0, cy1) for xc in (cx0, cx1)]
    lines += [(cx0, cx1, yc - h, yc + h) for yc in (cy0, cy1)]
    lines += [(xc - h, xc + h, cy0, ay1) for xc in (ax0, ax1)]
    lines += [(ax0, ax1, ay1 - h, ay1 + h), (ax0, cx0, cy0 - h, cy0 + h), (cx1, ax1, cy0 - h, cy0 + h)]
    return lines


class _Hall:
    """The drawn hall: shapes per material and the bounding box of each named thing."""

    def __init__(self) -> None:
        self.look = Look("hall", {name: PAINT_TILE if name == "paint" else None for name in MATERIALS})
        self.bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.walls: list[str] = []
        self.thing = ""

    def note(self, verts: np.ndarray) -> None:
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        if self.thing in self.bounds:
            lo, hi = np.minimum(lo, self.bounds[self.thing][0]), np.maximum(hi, self.bounds[self.thing][1])
        self.bounds[self.thing] = (lo, hi)

    def box(self, material: str, half, pos, radius: float = 0.003, turn=None, segments: int = 2) -> None:
        self.note(self.look.box(material, half, pos, radius, turn, segments))

    def add(self, material: str, shape, pos, axis: str = "z", turn=None) -> None:
        self.note(self.look.add(material, shape, pos, axis, turn))

    def cylinder(self, material: str, radius, length, pos, axis="z", chamfer=0.001, segments=16, turn=None) -> None:
        self.note(self.look.cylinder(material, radius, length, pos, axis, chamfer, segments, turn))


def _shelving(hall: _Hall, tag: str, origin: tuple[float, float], length: float, along: str, aisle: int, rng) -> None:
    """A run of steel shelving 2.6 m tall and 0.5 m deep with five decks of single bins.

    ``origin`` is the corner of the run on its aisle face; the run goes ``length`` along ``along`` ("x" or "y") and
    its depth goes away from the aisle (``aisle`` = +1: towards larger coordinates, -1: smaller)."""

    def place(s: float, d: float, z: float) -> tuple[float, float, float]:
        if along == "y":
            return (origin[0] + aisle * d, origin[1] + s, z)
        return (origin[0] + s, origin[1] + aisle * d, z)

    def size(hs: float, hd: float, hz: float) -> tuple[float, float, float]:
        return (hd, hs, hz) if along == "y" else (hs, hd, hz)

    n_up = int(length / 1.0) + 1
    step = length / (n_up - 1)
    for k in range(n_up):
        for d, dtag in ((0.025, "f"), (SHELF_DEPTH - 0.025, "b")):
            hall.thing = f"{tag}/up{k}{dtag}"
            at = place(k * step, d, 0.006 + (SHELF_HEIGHT - 0.006) / 2)
            hall.box("rack_blue", size(0.025, 0.025, (SHELF_HEIGHT - 0.006) / 2), at, 0.004)
            hall.thing = f"{tag}/foot{k}{dtag}"
            hall.box("galv", size(0.04, 0.04, 0.003), place(k * step, d, 0.003), 0.001)
            hall.thing = f"{tag}/up{k}{dtag}"
            hall.box("black", size(0.021, 0.021, 0.002), place(k * step, d, SHELF_HEIGHT + 0.0015), 0.001)
    bin_pitch, bin_half = 0.21, (0.095, 0.15, 0.085)  # along the run, depth, height
    n_bins = int((length - 0.12) / bin_pitch)
    first = (length - n_bins * bin_pitch) / 2 + bin_pitch / 2
    for j, z in enumerate(SHELF_LEVELS):
        for k in range(n_up - 1):  # a beam between neighbouring uprights, front and back
            for d, dtag in ((0.025, "f"), (SHELF_DEPTH - 0.025, "b")):
                hall.thing = f"{tag}/beam{j}_{k}{dtag}"
                hall.box(
                    "rack_blue", size(step / 2 - 0.026, 0.015, 0.035), place((k + 0.5) * step, d, z - 0.035), 0.003
                )
        hall.thing = f"{tag}/deck{j}"
        hall.box(
            "galv",
            size(length / 2 - 0.03, SHELF_DEPTH / 2 - 0.052, 0.012),
            place(length / 2, SHELF_DEPTH / 2, z - 0.012),
        )
        crate = int(rng.integers(0, n_bins - 1)) if rng.random() < 0.5 else -9  # a crate takes two places
        for b in range(n_bins):
            s = first + b * bin_pitch
            if b == crate:
                hall.thing = f"{tag}/crate{j}"
                at = place(s + bin_pitch / 2, 0.06 + 0.17, z + 0.0005 + 0.11)
                hall.box("bin_grey", size(0.20, 0.17, 0.11), at, 0.010)
                hall.box("dark", size(0.19, 0.16, 0.002), place(s + bin_pitch / 2, 0.06 + 0.17, z + 0.2215), 0.001)
                hall.box("dark", size(0.05, 0.001, 0.012), place(s + bin_pitch / 2, 0.0595, z + 0.17), 0.0005)
                continue
            if b == crate + 1 or rng.random() < 0.08:  # the crate's second place, or a gap in the row
                continue
            hall.thing = f"{tag}/bin{j}_{b}"
            colour = "bin_blue" if rng.random() < 0.6 else "bin_grey"
            hall.box(colour, size(*bin_half), place(s, 0.06 + bin_half[1], z + 0.0005 + bin_half[2]), 0.008, None, 1)
            hall.box("dark", size(0.078, 0.0008, 0.030), place(s, 0.0596, z + 0.118), 0.0004, None, 1)  # the opening
            hall.box("label", size(0.034, 0.0006, 0.012), place(s, 0.0598, z + 0.045), 0.0003, None, 1)  # blank card


def _cabinet(hall: _Hall, tag: str, centre, half, facing: str, machine: bool = False) -> None:
    """A white-grey control cabinet, or (``machine``) a machine enclosure: a sheet-metal body with rounded edges on
    a recessed plinth, a roof plate, doors standing proud with hinges and handles, and either a blank screen and
    louvres (cabinet) or windows and a signal light (machine). No text anywhere."""
    hall.thing = tag
    turn = rot("z", {"-y": 0.0, "+x": 90.0, "+y": 180.0, "-x": -90.0}[facing])
    w, d = (half[1], half[0]) if facing in ("+x", "-x") else (half[0], half[1])  # half width, half depth
    height, base = 2 * half[2], 0.08
    origin = np.array([centre[0], centre[1], 0.0])

    def put(material: str, size, local, radius: float = 0.003) -> None:
        hall.box(material, size, origin + turn @ np.asarray(local, float), radius, turn)

    def rod(material: str, radius: float, length: float, local, axis: str = "z") -> None:
        hall.cylinder(material, radius, length, origin + turn @ np.asarray(local, float), axis, 0.001, 14, turn)

    put("paint", (w, d, height / 2), (0.0, 0.0, base + height / 2), 0.012)
    put("dark", (w - 0.02, d - 0.02, base / 2), (0.0, 0.0, base / 2))
    put("galv", (w + 0.008, d + 0.008, 0.012), (0.0, 0.0, base + height + 0.012), 0.004)
    front = -d
    doors = 2 if machine else 1
    span = (2 * w - 0.03) / doors
    door_w = span - 0.010
    z0, z1 = base + 0.04, base + height - 0.04
    proud = front - 0.010  # the doors' outer face
    for k in range(doors):
        cx = (k - (doors - 1) / 2) * span
        side = -1 if k == 0 else 1  # the hinges are on the outer edge
        put("paint", (door_w / 2, 0.006, (z1 - z0) / 2), (cx, front - 0.004, (z0 + z1) / 2), 0.004)
        for hz in (z0 + 0.15, (z0 + z1) / 2, z1 - 0.15):
            rod("galv", 0.008, 0.06, (cx + side * (door_w / 2 - 0.006), proud - 0.004, hz))
        grip = 0.20 if machine else 0.07
        put("handle", (0.011, 0.010, grip), (cx - side * (door_w / 2 - 0.045), proud - 0.010, 1.05), 0.004)
        if machine:  # a window in each door
            put("handle", (door_w / 2 - 0.10, 0.003, 0.33), (cx + side * 0.03, proud - 0.003, 1.55), 0.002)
            put("glass", (door_w / 2 - 0.12, 0.003, 0.31), (cx + side * 0.03, proud - 0.005, 1.55), 0.002)
        else:  # a blank screen, and louvres near the floor
            put("handle", (0.10, 0.003, 0.08), (cx, proud - 0.003, 1.45), 0.002)
            put("glass", (0.086, 0.003, 0.066), (cx, proud - 0.005, 1.45), 0.002)
            for j in range(6):
                put("dark", (door_w / 2 - 0.08, 0.0015, 0.006), (cx, proud - 0.0015, z0 + 0.10 + j * 0.028), 0.001)
    if machine:  # a signal light on the roof, towards the front
        top = base + height + 0.024
        at = (w - 0.15, front + 0.15)
        rod("galv", 0.012, 0.14, (*at, top + 0.07))
        for j, lamp in enumerate(("lamp_green", "lamp_amber", "lamp_red")):
            rod(lamp, 0.026, 0.048, (*at, top + 0.14 + 0.024 + j * 0.05))
        rod("black", 0.027, 0.012, (*at, top + 0.14 + 0.15 + 0.006))


def _column(hall: _Hall, tag: str, x: float, y: float, web_x: bool, height: float) -> None:
    """A white rolled H-section column on a base plate with four anchor nuts; the web runs along x if ``web_x``."""
    hall.thing = tag
    turn = None if web_x else rot("z", 90.0)
    section = plant_look.i_section(0.264, 0.26, 0.014, 0.022, 0.020)
    hall.add("column", meshkit.prism(section, height - 0.02), (x, y, 0.02 + (height - 0.02) / 2), "z", turn)
    plate = meshkit.plate(meshkit.rounded_rectangle(0.38, 0.27, 0.015), 0.02, chamfer=0.003)
    hall.add("galv", plate, (x, y, 0.0), "z", turn)
    for sa in (-1, 1):
        for sb in (-1, 1):
            local = np.array([sa * 0.163, sb * 0.095, 0.0])
            at = (local if web_x else rot("z", 90.0) @ local) + np.array([x, y, 0.02])
            hall.add("galv", plant_look.hex_head(0.030, 0.016), at + np.array([0.0, 0.0, 0.008]))
            hall.cylinder("galv", 0.009, 0.012, at + np.array([0.0, 0.0, 0.022]), "z", 0.002, 10)


def _bollard(hall: _Hall, tag: str, x: float, y: float) -> None:
    """A yellow steel bollard: a flange bolted to the floor, the tube, a black band and a black cap."""
    hall.thing = tag
    hall.cylinder("galv", 0.085, 0.010, (x, y, 0.005), "z", 0.002, 24)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        hall.add("galv", plant_look.hex_head(0.016, 0.008), (x + 0.070 * math.cos(a), y + 0.070 * math.sin(a), 0.014))
    hall.cylinder("yellow", 0.055, 0.99, (x, y, 0.010 + 0.495), "z", 0.003, 28)
    hall.cylinder("black", 0.0556, 0.08, (x, y, 0.80), "z", 0.0005, 28)
    hall.cylinder("black", 0.058, 0.04, (x, y, 1.02), "z", 0.012, 28)


def _draw(geom: SurroundGeom) -> _Hall:
    """Everything that stands in the hall (deterministic)."""
    g = geom
    hall = _Hall()
    rng = np.random.default_rng(91)
    h = g.wall_height
    xm, xp, ys = g.wall_back, g.wall_front, g.wall_side
    for wname, ((wx, wy), (hx, hy)) in wall_slabs(RoomSpec(g.wall_back, g.wall_front, g.wall_side, h)).items():
        hall.bounds[f"wall_{wname}"] = (np.array([wx - hx, wy - hy, 0.0]), np.array([wx + hx, wy + hy, h]))
        hall.walls.append(_box(f"wall_{wname}", (hx, hy, h / 2), (wx, wy, h / 2), material="wall"))
    # shelving: along the back wall and along the +y side, each facing the aisle
    _shelving(hall, "shelfB", (xm + 0.75, -1.6), 3.8, "y", -1, rng)
    _shelving(hall, "shelfL", (-1.5, ys - 0.85), 3.1, "x", 1, rng)
    # columns of the hall (white H-section steel) with their base plates: on the wall lines, where a column
    # belongs (a roof-less room has nothing for a free-standing one to carry); (x, y, web along x?)
    columns = (
        [(xm + COLUMN_IN, 2.7, False)]  # back wall, past the shelving that ends at y 2.2
        + [(xp - COLUMN_IN, y, False) for y in (-2.0, 0.0, 2.0)]  # front wall
        + [(x, -(ys - COLUMN_IN), True) for x in (-0.4, 0.8)]  # -y wall, clear of the machine enclosure beside it
        + [(2.6, ys - COLUMN_IN, True)]  # +y wall, past the shelving that ends at x 1.6
    )
    for k, (x, y, web_x) in enumerate(columns):
        _column(hall, f"col{k}", x, y, web_x, h)
    # a machine enclosure and control cabinets (white-grey), each against a wall with its doors to the hall
    _cabinet(hall, "machine1", (-1.5, -2.3), (0.8, 0.5, 1.15), "+y", machine=True)
    for k, y in enumerate((0.62, 1.22)):
        _cabinet(hall, f"cab{k}", (xp - 0.36, y), (0.3, 0.28, 1.0), "-x")
    for k, x in enumerate((1.6, 2.2)):
        _cabinet(hall, f"cabR{k}", (x, -2.65), (0.28, 0.3, 0.95), "+y")
    # yellow bollards at the corners of the cell and at the conveyor's ends, inside the cell's floor line
    for k, (x, y) in enumerate(((1.20, -1.30), (1.20, 1.30), (-0.40, -1.30), (-0.40, 1.30), (0.75, -1.30),
                                (0.75, 1.30))):  # fmt: skip
        _bollard(hall, f"bollard{k}", x, y)
    # nothing overhead: the room has no roof (fixtures.room), so no trays, pipes, ducts or lamps hang from it
    return hall


def hall_layout(
    geom: SurroundGeom,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[tuple[float, float, float, float]]]:
    """Bounding boxes ``{name: (lo, hi)}`` of every thing in the hall (frame: the floor, z up; a name is
    ``thing`` or ``group/thing``) and the floor lines as rectangles (x0, x1, y0, y1)."""
    return _draw(geom).bounds, floor_lines(geom)


def _box(name: str, half, pos, material: str) -> str:
    hs = " ".join(f"{v:.4f}" for v in half)
    at = " ".join(f"{v:.4f}" for v in pos)
    return f'<geom name="{name}" type="box" size="{hs}" pos="{at}" material="{material}" {plant_look.LOOK_ATTRS}/>'


def build_surround_asset(geom: SurroundGeom, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _save_rgba(directory / "floor_plant.png", floor_map(geom))
    _save_rgba(directory / "tex_wall.png", wall_map())
    surfaces.save_map(directory / "tex_paint.png", plant_look.satin(75, 256, (0.83, 0.83, 0.80), 0.02))
    hall = _draw(geom)
    meshes, drawn = hall.look.write(directory)
    geoms = hall.walls + drawn
    materials = "\n    ".join(
        f'<material name="{name}" {"texture=" + chr(34) + "t_paint" + chr(34) + " " if name == "paint" else ""}'
        f'rgba="{" ".join(f"{c:.3g}" for c in rgba)}" specular="{spec:.3g}" shininess="{shine:.3g}"/>'
        for name, (rgba, spec, shine) in MATERIALS.items()
    )
    newline = "\n"
    (directory / "model.xml").write_text(f"""<mujoco model="plant_surround">
  <compiler texturedir="." meshdir="."/>
  <asset>
    <texture name="t_wall" type="2d" file="tex_wall.png"/>
    <texture name="t_paint" type="2d" file="tex_paint.png"/>
    <material name="wall" texture="t_wall" texrepeat="6 1" texuniform="false" specular="0.05" shininess="0.1"/>
    {materials}
    {(newline + "    ").join(meshes)}
  </asset>
  <worldbody>
    <body name="surround">
{newline.join("      " + s for s in geoms)}
    </body>
  </worldbody>
</mujoco>
""")


def surround_asset(geom: SurroundGeom, *, model_dir: str = "fixtures/camshaft_surround/v0") -> Path:
    parameters = surround_parameters(geom)
    return resolve_model(model_dir, parameters, lambda d: build_surround_asset(geom, d))
