"""Articulated die-cut folding box of ``BoxFolding-v0``: a FEFCO 0427 self-locking mailer that two arms erect open.

One articulated body tree, built by code. A free floor panel carries six one-degree-of-freedom creases (hinges) that
the robot folds::

    floor ─┬─ end_pos   (hinge on the +x edge, folds up)        side walls (the outer leaf of the double wall)
           ├─ end_neg   (hinge on the -x edge, folds up)
           ├─ front     (hinge on the -y edge, folds up)        front wall
           └─ back ──── lid ──── tuck                           back wall, lid, front flap of the lid

At zero angle the blank lies flat; a positive angle folds a flap up and over the floor: 90 degrees is a wall standing,
the lid at 90 degrees (on a standing back wall) is horizontal, the front flap at 90 degrees points down. Frame of the
floor body: origin at the middle of the floor mid-plane, ``+x`` along the length, ``+y`` towards the lid, ``+z`` up.

Shape: the FEFCO 0427 dieline at 75 % of a 22 x 16 x 6 cm blank (16.5 x 12 x 4.5 cm), proportions read from the
dieline drawing. Approximations in v0:

* the four corner flaps of the front and back wall are hinged and follow their wall's angle on their own;
* each side wall has a solid ridge and inner leaf. The gripper rolls them over to form the double wall.
  The lock tab and the hole in the floor have no contact geometry of their own.
* the lid's two side flaps and the two rounded ears of its front flap are drawn rigid and open (this task version
  ends with the open box; closing is not part of it);
* the ridge is wider than the dieline's so that the stacked layers do not coincide.

The corner flaps, lid wings and ears all make contact with grippers and the station.

Physics (``PARAMETER_TABLE`` has the numbers, each with an evidence tag):

* The six robot-folded panels are thin boxes, colliding with the table and the grippers, never with each other: the
  pairs are excluded, so a folded box adds no contacts of its own.
* Cardboard memory: every crease has a weak spring toward flat plus dry (friction-loss) torque larger than the spring
  torque at a standing wall. A flap therefore stays where it is pushed and does not spring back or sag.
* Snap lock (an APPROXIMATION of tabs and slots): each crease owns a joint-equality constraint holding it at 90
  degrees, inactive at reset. ``update_locks`` activates it when its rule is met (angle within ``lock_tol`` of 90
  degrees and, for the side walls, the front and back wall locked (they fold over the corner flaps); for the front flap, the lid up and the front wall
  locked; for the lid, the front flap locked) and latches it. The locks live in ``data.eq_active``, so
  ``mj_resetData`` releases them. The caller (the task process) must call ``update_locks`` after each physics step.

Appearance is artistic, not measured. The whole blank is one image at true scale, drawn flat (the dieline): the
inside face and the outside face side by side, 2048 px per metre, from master images of kraft board baked with
Blender at build time and committed (``assets/baked/cardboard``: liner with the washboard of its flutes; a cut edge
with the fluting as geometry). Painted on top by code: the scored creases, the rims of the two through-slots and a
darker rim along every cut. Every panel and leaf is drawn as a thin mesh that takes its own piece of that image, so
fibre and flutes run on across creases as on a real blank, and its cut edges show the fluting at scale. The boxes
that collide are hidden (geom group 3). ``liner`` is the inside face and ``outer`` the outside: ``"kraft"`` (the
default for both, a plain kraft mailer) or ``"white"``. No text, no brand.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "folding-box-6-fefco0427"  # part of the asset parameters, so that cached older designs are rebuilt
MODEL_DIR = "objects/folding_box/v0"
PANELS = ("floor", "end_pos", "end_neg", "front", "back", "lid", "tuck")
HINGES = ("end_pos", "end_neg", "front", "back", "lid", "tuck")  # panel name = name of the crease joint it hangs on
WALLS = ("end_pos", "end_neg", "front", "back")
FOLDED = math.pi / 2  # every crease folds to this angle
SOLREF = (
    "0.01 1"  # firm contact: a 2 g flap needs it, MuJoCo's default 0.02 s lets a pad sink through (clamped to 2 dt)
)
SOLIMP = "0.99 0.999 0.0005 0.5 2"
CHAIN_HOLD = {"back": 1.2, "lid": 2.0}  # dry torque of these creases over the gravity moment of what hangs from them
BAKED = Path(__file__).resolve().parent / "baked" / "cardboard"  # master images (Blender, build time)
SHEET = 0.5  # m, side of the square the flat blank is drawn in, per face
SHEET_PX = 1024  # its side in the atlas (2048 px per metre)
EDGE_TILE = 0.256  # m of cut edge in the master image (80 flutes: it repeats)
EDGE_ROWS = 16  # rows of the atlas that hold the cut edge
EDGE_BOARD = (6, 26)  # rows of the master edge image that hold the board
_GAP = 0.0029  # m, spacing of two stacked layers of board (thickness plus 0.4 mm)
_CLEAR = 0.00165  # m, keeps an automatic flap off the panel it turns against
# Secondary leaves coupled to the main panels: name -> (parent body panel, driving crease)
FOLLOWERS = {
    "front_flap_pos": ("front", "front"),
    "front_flap_neg": ("front", "front"),
    "back_flap_pos": ("back", "back"),
    "back_flap_neg": ("back", "back"),
    "ridge_pos": ("end_pos", "end_pos"),
    "inner_pos": ("ridge_pos", "end_pos"),
    "ridge_neg": ("end_neg", "end_neg"),
    "inner_neg": ("ridge_neg", "end_neg"),
}


@dataclass(frozen=True)
class FoldingBoxParams:
    """Dimensions and material of the blank (SI units). Evidence per row: ``PARAMETER_TABLE``."""

    floor_l: float = 0.165  # floor length along x (the side walls hinge on its ends)
    floor_w: float = 0.12  # floor depth along y (front and back walls hinge on its long edges)
    wall_h: float = 0.045  # height of the four walls
    tuck_len: float = 0.045  # front flap of the lid
    board_t: float = 0.0025  # board thickness (collision and visual)
    areal_density: float = 0.50  # kg/m^2 of single-wall board
    friction: float = 0.6  # sliding friction of cardboard on a finger pad or wood
    crease_stiffness: float = 0.003  # N m/rad toward flat
    crease_frictionloss: float = 0.005  # N m dry torque of a crease (holds a flap anywhere up to ~95 degrees)
    crease_damping: float = 0.0005  # N m s/rad
    crease_armature: float = (
        5e-5  # kg m^2: numerical inertia of a crease (a 2 g flap would otherwise give a feather-soft contact)
    )
    lock_tol: float = 0.14  # rad: how close to 90 degrees a crease must be for its lock to engage
    judge_tol: float = 0.20  # rad: how close to 90 degrees counts as folded for the pure judge
    memory_lift: float = 0.10  # rad: nominal angle flaps rest at when lying on the table (from the video)
    corner_len: float = 0.059  # corner flap of the front and back wall (hinged, follows its wall)
    ridge_w: float = 0.0087  # top ridge between the two leaves of a side wall (solid)
    tab_len: float = 0.039  # lock tab of a side wall and the floor slot it belongs to (visual)
    lid_flap_w: float = 0.040  # side flap of the lid (rigid)
    ear_len: float = 0.040  # rounded ear of the lid's front flap (rigid)
    liner: str = "kraft"  # inside face (up when flat): "kraft" or "white"
    outer: str = "kraft"  # outside face: "kraft" (a plain kraft mailer) or "white" (white-top liner)

    def __post_init__(self) -> None:
        values = [getattr(self, f.name) for f in fields(self) if f.name not in ("liner", "outer")]
        if min(values) < 0 or min(self.floor_l, self.floor_w, self.wall_h, self.board_t, self.areal_density) <= 0:
            raise ValueError("dimensions and densities must be positive")
        if self.liner not in ("white", "kraft") or self.outer not in ("white", "kraft"):
            raise ValueError("liner and outer must be 'white' or 'kraft'")
        if self.floor_w < 3 * self.board_t or self.floor_l <= self.floor_w * 0.5:
            raise ValueError("floor too small for the board thickness")
        if self.corner_len >= self.floor_w / 2 or self.ridge_w < 3 * self.board_t or self.tab_len >= self.floor_w:
            raise ValueError("corner flaps meet inside the side wall, the ridge holds three layers, the tab is shorter")

    @property
    def lid_len(self) -> float:
        """Lid depth: from the back wall to the front wall."""
        return self.floor_w - 2 * self.board_t

    def spans(self, panel: str) -> tuple[float, float]:
        """(size across the hinge, size away from the hinge) of a panel (m), as drawn and colliding."""
        t, length, width = self.board_t, self.floor_l, self.floor_w
        return {
            "floor": (length, width),
            "end_pos": (width - t, self.wall_h),
            "end_neg": (width - t, self.wall_h),
            "front": (length - 4 * _GAP, self.wall_h),  # its corner flaps sit inside the double side walls
            "back": (length - 4 * _GAP, self.wall_h),
            "lid": (length - t, self.lid_len),
            "tuck": (length - t, self.tuck_len),
        }[panel]

    def crease_hold(self, panel: str) -> float:
        """Dry torque of a crease (N m), based on the flat main panels' weight and a fixed friction floor.
        This empirical rule omits the secondary leaves and wings. Their mass is included in the dynamics."""
        chain = {"back": ("back", "lid", "tuck"), "lid": ("lid", "tuck")}.get(panel)
        if chain is None:
            return self.crease_frictionloss
        moment, offset = 0.0, 0.0
        for q in chain:
            away = self.spans(q)[1]
            moment += self.mass(q) * 9.81 * (offset + away / 2)
            offset += away
        return max(self.crease_frictionloss, CHAIN_HOLD[panel] * moment)

    def mass(self, panel: str) -> float:
        """Mass of a main rectangular panel (kg), excluding the secondary leaves and wings."""
        a, b = self.spans(panel)
        return self.areal_density * a * b

    @property
    def total_mass(self) -> float:
        leaves = sum(_leaf_mass(self, key) for key in FOLLOWERS)
        wings = sum(_wing_mass(self, top) for body, _, top, _ in _outlines(self) if body in ("lid", "tuck"))
        return sum(self.mass(p) for p in PANELS) + leaves + wings

    def to_dict(self) -> dict:
        return asdict(self)


# (name, value of the default, unit, evidence tag, note). Tags: measured-in-video (relative to the table or the
# ViperX gripper seen in the clip, not metric ground truth), standard-value (catalogue/handbook), assumed.
PARAMETER_TABLE: tuple[tuple[str, float | str, str, str, str], ...] = (
    ("floor_l", 0.165, "m", "assumed", "FEFCO 0427 dieline length (22 cm) at 75 %"),
    ("floor_w", 0.12, "m", "assumed", "FEFCO 0427 dieline width at 75 % (user's choice for the ALOHA cell)"),
    ("wall_h", 0.045, "m", "assumed", "FEFCO 0427 dieline height at 75 %"),
    ("tuck_len", 0.045, "m", "assumed", "front flap of the lid, as high as the walls (dieline)"),
    ("corner_len", 0.059, "m", "assumed", "corner flap of the front and back wall, read from the dieline"),
    ("ridge_w", 0.0087, "m", "assumed", "wider than the dieline's so that three layers of board do not coincide"),
    ("tab_len", 0.039, "m", "assumed", "side wall tab and floor slot, read from the dieline"),
    ("lid_flap_w", 0.040, "m", "assumed", "lid side flap, read from the dieline"),
    ("ear_len", 0.040, "m", "assumed", "rounded ear of the front flap, read from the dieline"),
    ("board_t", 0.0025, "m", "standard-value", "single-wall corrugated board, 1.5-4 mm (STUDY.md: edges unresolved)"),
    ("areal_density", 0.50, "kg/m^2", "standard-value", "single-wall kraft corrugated, 400-600 g/m^2"),
    ("friction", 0.6, "-", "standard-value", "paper/cardboard on rubber or wood 0.4-0.7"),
    ("crease_stiffness", 0.003, "N m/rad", "assumed", "scored cardboard crease, weak memory toward flat"),
    ("crease_frictionloss", 0.005, "N m", "assumed", "dry torque; chosen so a flap holds where pushed (see module)"),
    ("crease_damping", 0.0005, "N m s/rad", "assumed", "numerical damping of the flaps"),
    ("lock_tol", 0.14, "rad", "assumed", "tab-to-slot engagement window around 90 degrees"),
    ("memory_lift", 0.10, "rad", "measured-in-video", "flaps rest slightly raised at the start of the clip"),
    ("folded_angle", FOLDED, "rad", "measured-in-video", "walls stand at about 90 degrees in the finished box"),
    ("liner", "kraft", "-", "measured-in-video", "the face up on the flat blank (the inside of the box) is kraft"),
    (
        "outer",
        "kraft",
        "-",
        "assumed",
        "a plain kraft mailer, kraft on both faces, as the blanks in the maintainer's stills; the clip's box is white outside",
    ),
)


def box_parameters(params: FoldingBoxParams | None = None) -> dict:
    """The parameters recorded next to the asset (and its cache key)."""
    p = params or FoldingBoxParams()
    return {**p.to_dict(), "design": DESIGN}


def params_from_dict(parameters: Mapping) -> FoldingBoxParams:
    return FoldingBoxParams(**{k: v for k, v in parameters.items() if k != "design"})


def check_table(params: FoldingBoxParams | None = None) -> list[str]:
    """Rows of ``PARAMETER_TABLE`` that disagree with the dataclass defaults (empty when consistent)."""
    p = params or FoldingBoxParams()
    return [
        f"{name}: table {value!r} != {getattr(p, name)!r}"
        for name, value, *_ in PARAMETER_TABLE
        if hasattr(p, name) and getattr(p, name) != value
    ]


# ---------------------------------------------------------------------------------------------------------- textures


def _master(name: str, size: tuple[int, int] | None = None) -> np.ndarray:
    """A baked master image as floats in 0..1 (height, width, 3), resampled to ``size`` (width, height) if given."""
    from PIL import Image

    with Image.open(BAKED / f"{name}.png") as im:
        im = im.convert("RGB")
        if size is not None and im.size != size:
            im = im.resize(size, Image.LANCZOS)
        return np.asarray(im, dtype=float) / 255.0


def _white_top(img: np.ndarray) -> np.ndarray:
    """A white-top liner from a kraft master: its relief and fibre kept, the colour taken to a warm off-white."""
    grey = img.mean(axis=2, keepdims=True)
    return np.clip((grey / grey.mean()) ** 0.8 * np.array([0.87, 0.85, 0.80]), 0.0, 1.0)


def flat_origins(p: FoldingBoxParams) -> dict[str, np.ndarray]:
    """Where the body frame of every panel and leaf sits on the flat blank (floor frame, x and y in metres)."""
    origin = {"floor": np.zeros(2)}
    layout = _layout(p)
    for panel in HINGES:  # parents come first in HINGES
        parent, hpos, _, _ = layout[panel]
        origin[panel] = origin[parent] + np.array(hpos[:2])
    for key, (parent, _) in FOLLOWERS.items():  # likewise in FOLLOWERS
        origin[key] = origin[parent] + np.array(_follower_frame(p, key)[0][:2])
    return origin


def blank_centre(p: FoldingBoxParams) -> np.ndarray:
    """Centre of the flat blank's bounding box (floor frame): the middle of the drawn sheet."""
    low, high = -(p.floor_w / 2 + p.wall_h), p.floor_w / 2 + p.wall_h + p.lid_len + p.tuck_len
    return np.array([0.0, (low + high) / 2])


def _sheet_px(p: FoldingBoxParams, xy: np.ndarray) -> np.ndarray:
    """Blank coordinates (m) -> pixel (column, row) of one face of the sheet image. Rows run with +y: MuJoCo reads
    a mesh's texture coordinate v from the image's first row down, so the atlas is stored that way up."""
    q = (np.asarray(xy, float) - blank_centre(p)) / SHEET + 0.5
    return np.stack([q[..., 0] * SHEET_PX, q[..., 1] * SHEET_PX], axis=-1)


def creases(p: FoldingBoxParams) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every scored line of the blank as a segment (two end points, blank coordinates in metres)."""
    origin = flat_origins(p)
    out = []
    for panel in HINGES:
        across = p.spans(panel)[0]
        d = np.array([0.0, 1.0]) if panel in _ACROSS else np.array([1.0, 0.0])
        out.append((origin[panel] - d * across / 2, origin[panel] + d * across / 2))
    for key in FOLLOWERS:
        leaf = _follower_frame(p, key)[2][0]
        y0, y1 = float(leaf[:, 1].min()), float(leaf[:, 1].max())
        out.append((origin[key] + np.array([0.0, y0]), origin[key] + np.array([0.0, y1])))
    # The lid wings and tuck ears are rigid in v0, but scored on the same die.
    for panel, length in (("lid", p.lid_len), ("tuck", p.tuck_len)):
        for sign in (-1, 1):
            x = sign * p.spans(panel)[0] / 2
            out.append((origin[panel] + (x, _CLEAR), origin[panel] + (x, length - _CLEAR)))
    return out


def _slot_bounds(p: FoldingBoxParams) -> list[tuple[float, float, float]]:
    """Through-slots centred under the rolled leaves. Return x bounds and half length."""
    x = p.floor_l / 2 - p.ridge_w
    half = p.board_t / 2 + 0.0004
    if x <= half or p.tab_len == 0:
        return []
    length = min(p.tab_len + 0.002, p.floor_w - p.board_t)
    return [(cx - half, cx + half, length / 2) for cx in (-x, x)]


def _paint_sheet(img: np.ndarray, p: FoldingBoxParams, inside: bool) -> np.ndarray:
    """Scored creases, the floor's lock slots and a darker rim along every cut, on one face of the flat blank."""
    from PIL import Image, ImageDraw, ImageFilter

    img = img.copy()
    px_m = SHEET_PX / SHEET
    rows, cols = np.mgrid[0:SHEET_PX, 0:SHEET_PX]
    shade = np.ones((SHEET_PX, SHEET_PX))
    for a, b in creases(p):  # a crushed line: darker in the groove, a pale shoulder each side
        a_px, b_px = _sheet_px(p, a), _sheet_px(p, b)
        lo = np.floor(np.minimum(a_px, b_px) - 8).astype(int).clip(0, SHEET_PX)
        hi = np.ceil(np.maximum(a_px, b_px) + 8).astype(int).clip(0, SHEET_PX)
        c, r = cols[lo[1] : hi[1], lo[0] : hi[0]], rows[lo[1] : hi[1], lo[0] : hi[0]]
        ab = b_px - a_px
        t = (((c - a_px[0]) * ab[0] + (r - a_px[1]) * ab[1]) / max(1e-9, float(ab @ ab))).clip(0.0, 1.0)
        d = np.hypot(c - (a_px[0] + t * ab[0]), r - (a_px[1] + t * ab[1])) / px_m  # metres from the score
        groove = (0.40 if inside else 0.24) * np.exp(-((d / 0.0009) ** 2))
        shoulder = 0.10 * np.exp(-(((d - 0.0018) / 0.0006) ** 2))
        shade[lo[1] : hi[1], lo[0] : hi[0]] *= 1.0 - groove + shoulder
    mask = Image.new("L", (SHEET_PX, SHEET_PX), 0)
    draw = ImageDraw.Draw(mask)
    for body, _part, poly in _drawn_parts(p):
        pts = _sheet_px(p, flat_origins(p)[body] + poly[:, :2])
        draw.polygon([tuple(v) for v in pts], fill=255)
    solid = np.asarray(mask, dtype=float) / 255.0
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(2.2)), dtype=float) / 255.0
    shade *= 1.0 - 0.22 * solid * np.clip((1.0 - soft) * 2.2, 0.0, 1.0)  # the cut rim: crushed and a little darker
    img *= shade[..., None]
    # Bleed under the open cut so filtered texels form a dark, crushed lip.
    for left, right, half in _slot_bounds(p):
        a_px = _sheet_px(p, np.array([left, -half]))
        b_px = _sheet_px(p, np.array([right, half]))
        c0, c1, r0, r1 = round(a_px[0]), round(b_px[0]) + 1, round(a_px[1]), round(b_px[1]) + 1
        img[r0:r1, c0:c1] = (0.16, 0.11, 0.06)
    return np.clip(img, 0.0, 1.0)


def _edge_strip() -> np.ndarray:
    """The cut edge across the whole atlas width (``EDGE_ROWS`` rows): the board's rows of the master, repeated."""
    from PIL import Image

    board = _master("edge")[EDGE_BOARD[0] : EDGE_BOARD[1]]
    tile_px = round(EDGE_TILE / (2 * SHEET) * 2 * SHEET_PX)  # the atlas is 2 x SHEET wide
    tile = Image.fromarray((board * 255).round().astype(np.uint8)).resize((tile_px, EDGE_ROWS), Image.LANCZOS)
    tile = np.asarray(tile, dtype=float) / 255.0
    return np.tile(tile, (1, -(-2 * SHEET_PX // tile_px), 1))[:, : 2 * SHEET_PX]


def write_textures(directory: Path, p: FoldingBoxParams) -> None:
    """``tex_fbox_atlas.png``: the cut edge in the first rows, then the flat blank's inside face | its outside face."""
    faces = []
    for inside, kind, name in ((True, p.liner, "liner_inside"), (False, p.outer, "liner_outside")):
        img = _master(name, (SHEET_PX, SHEET_PX))
        if kind == "white":
            img = _white_top(img)
        else:
            # Retain the master fibre pattern through the folds, with a browner, less reflective liner.
            mean = img.mean(axis=(0, 1))
            img = (mean + 1.6 * (img - mean)) * (0.94, 0.87, 0.78)
        faces.append(_paint_sheet(img, p, inside))
    atlas = np.concatenate([_edge_strip(), np.concatenate(faces, axis=1)], axis=0)
    surfaces.save_map(directory / "tex_fbox_atlas.png", atlas)


# ------------------------------------------------------------------------------------------------------------ MJCF

# Panel frames. Every panel body sits on its crease; ``away`` is the direction from the crease along the flat panel,
# ``across`` the direction along the crease, ``z`` the inside face. The visual meshes are massless. Hidden contact
# geoms (group 3) are boxes for panels and hinged leaves, convex mesh hulls for the rigid lid wings and ears.

_AWAY = {
    "end_pos": (1.0, 0.0, 0.0),
    "end_neg": (-1.0, 0.0, 0.0),
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "lid": (0.0, 1.0, 0.0),
    "tuck": (0.0, 1.0, 0.0),
}
_ACROSS = {"end_pos": (0.0, 1.0, 0.0), "end_neg": (0.0, 1.0, 0.0)}
_COLLISION_GROUP = 3  # hidden in renders (the default shows groups 0-2)


def _vec(panel: str, which: str) -> np.ndarray:
    if which == "away":
        return np.array(_AWAY[panel])
    return np.array(_ACROSS.get(panel, (1.0, 0.0, 0.0)))


def _layout(
    p: FoldingBoxParams,
) -> dict[str, tuple[str, tuple[float, float, float], tuple[float, float, float], tuple]]:
    """Hinge placement. Returns panel -> (parent panel, hinge position in the parent frame, axis, geom centre)."""
    length, width = p.floor_l, p.floor_w
    return {
        "end_pos": ("floor", (length / 2, 0, 0), (0, -1, 0), (p.wall_h / 2, 0, 0)),
        "end_neg": ("floor", (-length / 2, 0, 0), (0, 1, 0), (-p.wall_h / 2, 0, 0)),
        "front": ("floor", (0, -width / 2, 0), (-1, 0, 0), (0, -p.wall_h / 2, 0)),
        "back": ("floor", (0, width / 2, 0), (1, 0, 0), (0, p.wall_h / 2, 0)),
        "lid": ("back", (0, p.wall_h, 0), (1, 0, 0), (0, p.lid_len / 2, 0)),
        "tuck": ("lid", (0, p.lid_len, 0), (1, 0, 0), (0, p.tuck_len / 2, 0)),
    }


def frame_offset(p: FoldingBoxParams, panel: str) -> np.ndarray:
    """Fixed rotation of a panel's body frame relative to its parent's (identity for every panel)."""
    return np.eye(3)


def _fmt(values: Sequence[float]) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _box(
    name: str,
    half: Sequence[float],
    centre: Sequence[float],
    mass: float,
    p: FoldingBoxParams,
    material: str,
    *,
    hidden: bool = False,
    xyaxes: Sequence[float] | None = None,
) -> str:
    axes = f' xyaxes="{_fmt(xyaxes)}"' if xyaxes is not None else ""
    group = f' group="{_COLLISION_GROUP}"' if hidden else ""
    return (
        f'<geom name="{name}" type="box" size="{_fmt(half)}" pos="{_fmt(centre)}"{axes}{group} '
        f'mass="{mass:.6g}" friction="{p.friction:.3g} 0.005 0.0001" '
        f'solref="{SOLREF}" solimp="{SOLIMP}" material="{material}"/>'
    )


def _geom(p: FoldingBoxParams, panel: str, centre: Sequence[float]) -> str:
    """The floor's collision geom (hidden: the floor is drawn by its mesh)."""
    across, away = p.spans(panel)
    return _box(
        "{n}_" + panel, (across / 2, away / 2, p.board_t / 2), centre, p.mass(panel), p, "fbox_floor", hidden=True
    )


def _geoms(p: FoldingBoxParams, panel: str, centre: Sequence[float]) -> list[str]:
    """The collision geom of a hinged panel (hidden: the panel is drawn by its mesh)."""
    across, away = p.spans(panel)
    a_vec = _vec(panel, "away")
    half = (away / 2, across / 2) if a_vec[0] else (across / 2, away / 2)
    return [_box("{n}_" + panel, (*half, p.board_t / 2), centre, p.mass(panel), p, "fbox_flap", hidden=True)]


def _follower_frame(p: FoldingBoxParams, key: str) -> tuple[tuple, tuple, list[np.ndarray]]:
    """Hinge position in the parent frame, hinge axis and the flat outlines (body frame) of an automatic leaf."""
    s = 1.0 if key.endswith("pos") else -1.0

    def rect(x0, x1, y0, y1) -> np.ndarray:
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        return np.array([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)])

    if "flap" in key:  # corner flap: hinged on the wall's end, folds towards the inside of the box
        out = -1.0 if key.startswith("front") else 1.0
        hinge = (s * (p.floor_l / 2 - 2 * _GAP), 0.0, 0.0)
        return hinge, (0.0, -s, 0.0), [rect(0, s * p.corner_len, out * _CLEAR, out * (p.wall_h - _CLEAR))]
    half = (p.floor_w - p.board_t) / 2 - 0.0004
    if key.startswith("ridge"):
        return (s * p.wall_h, 0.0, 0.0), (0.0, -s, 0.0), [rect(0, s * p.ridge_w, -half, half)]
    drop = p.wall_h - _CLEAR
    leaf = rect(0, s * drop, -half, half)
    tab = rect(s * drop, s * (drop + 0.0055), -p.tab_len / 2, p.tab_len / 2)
    return (s * p.ridge_w, 0.0, 0.0), (0.0, -s, 0.0), [leaf, tab]


def _leaf_mass(p: FoldingBoxParams, key: str) -> float:
    """Mass of a rectangular leaf envelope without the visual locking tab."""
    length, width = np.ptp(_follower_frame(p, key)[2][0][:, :2], axis=0)
    return float(length * width * p.areal_density)


def _wing_mass(p: FoldingBoxParams, polygon: np.ndarray) -> float:
    """Area of a rigid die-cut wing or ear times board density."""
    x, y = polygon[:, :2].T
    return float(0.5 * p.areal_density * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def _prism(poly: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    z = np.array([0.0, 0.0, t / 2])
    return poly + z, poly - z


def _outlines(p: FoldingBoxParams, *, sleep_reference: bool = False) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Drawn-only parts: (body, part, body-frame vertices of the top face, of the bottom face), thickness ``board_t``."""
    out: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for key in FOLLOWERS:
        for k, poly in enumerate(_follower_frame(p, key)[2]):
            # Clip the free corners of the dust flaps, rolled leaves and locking tongues.
            # Keep _follower_frame rectangular: the same data also sizes hidden contact boxes.
            if not sleep_reference and not key.startswith("ridge"):
                tip = np.argmax(abs(poly[:, 0]))
                end = poly[tip, 0]
                bevel = min(0.003 if k else 0.006, *np.ptp(poly[:, :2], axis=0) * 0.4)
                clipped = []
                for i, point in enumerate(poly):
                    if point[0] != end or not bevel:
                        clipped.append(point)
                        continue
                    for j in (i - 1, (i + 1) % len(poly)):
                        delta = poly[j] - point
                        clipped.append(point + delta * (bevel / np.linalg.norm(delta)))
                poly = np.array(clipped)
            out.append((key, f"leaf{k}", *_prism(poly, p.board_t)))
    half_lid, half_tuck = (p.floor_l - p.board_t) / 2, (p.floor_l - p.board_t) / 2
    depth, inset = p.lid_len, min(0.010, p.lid_len / 4)
    for s, side in ((1.0, "pos"), (-1.0, "neg")):
        flap = np.array(
            [(s * half_lid, _CLEAR, 0), (s * (half_lid + 0.92 * p.lid_flap_w), inset, 0),
             (s * (half_lid + p.lid_flap_w), 1.5 * inset, 0),
             (s * (half_lid + p.lid_flap_w), depth - 1.5 * inset, 0),
             (s * (half_lid + 0.92 * p.lid_flap_w), depth - inset, 0), (s * half_lid, depth - _CLEAR, 0)]
        )  # fmt: skip
        if sleep_reference:
            # Original v0 envelopes. MuJoCo includes even massless visuals in angular sleep tests.
            flap = np.array(
                [
                    (s * half_lid, _CLEAR, 0),
                    (s * (half_lid + p.lid_flap_w), 0.009, 0),
                    (s * (half_lid + p.lid_flap_w), depth - 0.009, 0),
                    (s * half_lid, depth - _CLEAR, 0),
                ]
            )
        out.append(("lid", f"flap_{side}", *_prism(flap, p.board_t)))
        reach = p.tuck_len - _CLEAR
        slope = 0.0 if sleep_reference else 0.22
        arc = [
            (
                s * (half_tuck + p.ear_len * math.cos(a)),
                _CLEAR + (reach - _CLEAR) * (slope + (1 - slope) * math.sin(a)),
                0,
            )
            for a in np.linspace(0.0, math.pi / 2, 9 if sleep_reference else 16)
        ]
        ear = np.array([(s * half_tuck, _CLEAR, 0), *arc])
        out.append(("tuck", f"ear_{side}", *_prism(ear, p.board_t)))
    return out


def _panel_rect(p: FoldingBoxParams, panel: str) -> np.ndarray:
    """The rectangle of a robot-folded panel in its own body frame (counter-clockwise, z = 0)."""
    across, away = p.spans(panel)
    if panel == "floor":
        (cx, cy), (hx, hy) = (0.0, 0.0), (across / 2, away / 2)
    else:
        cx, cy = _layout(p)[panel][3][:2]
        hx, hy = (away / 2, across / 2) if _vec(panel, "away")[0] else (across / 2, away / 2)
    return np.array([(cx - hx, cy - hy, 0), (cx + hx, cy - hy, 0), (cx + hx, cy + hy, 0), (cx - hx, cy + hy, 0)])


def _drawn_parts(p: FoldingBoxParams, *, sleep_reference: bool = False) -> list[tuple[str, str, np.ndarray]]:
    """Everything that is drawn: (body, part, flat outline in the body frame), the seven panels first."""
    parts = [(panel, "panel", _panel_rect(p, panel)) for panel in PANELS]
    parts += [(body, part, (top + bot) / 2) for body, part, top, bot in _outlines(p, sleep_reference=sleep_reference)]
    for i, (body, part, poly) in enumerate(parts):  # counter-clockwise, as the side faces assume
        x, y = poly[:, 0], poly[:, 1]
        if float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 0:
            parts[i] = (body, part, poly[::-1])
    return parts


def _panel_surface(p: FoldingBoxParams, body: str, poly: np.ndarray, *, score: bool):
    """Planar triangulation and oriented boundaries. Split rectangular panels at score shoulders and slots."""
    slots = _slot_bounds(p) if body == "floor" else []
    if score:
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        shoulder = np.minimum(0.0015, (hi - lo) / 4)
        xs = [lo[0], lo[0] + shoulder[0], hi[0] - shoulder[0], hi[0]]
        ys = [lo[1], lo[1] + shoulder[1], hi[1] - shoulder[1], hi[1]]
        if slots:
            xs.extend(x for left, right, _ in slots for x in (left, right))
            ys.extend((-slots[0][2], slots[0][2]))
            xs, ys = sorted(set(xs)), sorted(set(ys))
        poly = np.array([(x, y, 0.0) for y in ys for x in xs])
        triangles = []
        for row in range(len(ys) - 1):
            for col in range(len(xs) - 1):
                x, y = (xs[col] + xs[col + 1]) / 2, (ys[row] + ys[row + 1]) / 2
                if any(left < x < right and abs(y) < half for left, right, half in slots):
                    continue
                i = row * len(xs) + col
                j = i + len(xs)
                triangles.extend([(i, i + 1, j + 1), (i, j + 1, j)])
    else:
        # All other die-cut outlines are convex.
        triangles = [(0, i, i + 1) for i in range(1, len(poly) - 1)]
    # Internal edges cancel. The remaining edges wind clockwise around each hole.
    edges = {}
    for a, b, c in triangles:
        for i, j in ((a, b), (b, c), (c, a)):
            if (j, i) in edges:
                del edges[j, i]
            else:
                edges[i, j] = None
    return poly, triangles, list(edges)


def _mesh_xml(
    name: str, p: FoldingBoxParams, body: str, part: str, poly: np.ndarray, *, sleep_reference: bool = False
) -> str:
    """Extrude the cut sheet. Both faces share the dieline and the cut walls use the flute strip."""
    score = len(poly) == 4 and not sleep_reference
    poly, triangles, edges = _panel_surface(p, body, poly, score=score)
    n = len(poly)
    top, bot = _prism(poly, p.board_t)
    h = EDGE_ROWS / (SHEET_PX + EDGE_ROWS)
    xy = flat_origins(p)[body] + poly[:, :2]
    on_line = np.zeros((n, 0), dtype=bool)
    if score:
        # Compress the liner along the steel rule, leaving the back liner and the contact box intact.
        lines = np.array(creases(p))
        low, high = lines.min(axis=1), lines.max(axis=1)
        on_line = ((xy[:, None] >= low - 1e-8) & (xy[:, None] <= high + 1e-8)).all(axis=2)
        top[on_line.any(axis=1), 2] -= 0.24 * p.board_t
    q = (xy - blank_centre(p)) / SHEET + 0.5
    sheet_v = h + (1 - h) * q[:, 1]
    verts = [*top, *bot]
    uvs = [*np.stack([0.5 * q[:, 0], sheet_v], axis=1), *np.stack([0.5 + 0.5 * q[:, 0], sheet_v], axis=1)]
    faces = triangles + [(n + a, n + c, n + b) for a, b, c in triangles]
    v_top, v_bot = h * (1 - 0.5 / EDGE_ROWS), h * 0.5 / EDGE_ROWS
    for i, j in edges:
        base = len(verts)
        verts += [top[i], bot[i], bot[j], top[j]]
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        if (on_line[i] & on_line[j]).any():
            # A fold exposes intact kraft, unlike a cut. Wrap the outside liner around its edge.
            uvs += [uvs[n + i], uvs[n + i], uvs[n + j], uvs[n + j]]
            continue
        # Use the same flute phase across split edges of the floor.
        axis = np.argmax(abs(poly[j] - poly[i]))
        u = 0.5 + poly[i, axis] / (2 * SHEET)
        du = math.copysign(np.linalg.norm(poly[j] - poly[i]) / (2 * SHEET), poly[j, axis] - poly[i, axis])
        uvs += [(u, v_top), (u, v_bot), (u + du, v_bot), (u + du, v_top)]
    verts_a, faces_a = np.array(verts), np.array(faces)
    return (
        f'<mesh name="{name}_m_{body}_{part}" vertex="{_fmt(verts_a.ravel())}" texcoord="{_fmt(np.ravel(uvs))}" '
        f'face="{" ".join(str(int(i)) for i in faces_a.ravel())}"/>'
    )


def _hinge_range(panel: str) -> tuple[float, float]:
    """Joint range (rad); written to the MJCF in degrees (the compiler's default angle unit)."""
    return {"lid": (-1.75, 3.40), "tuck": (-0.05, 2.0)}.get(panel, (-0.05, 1.75))


def asset_xml(p: FoldingBoxParams, name: str = "fbox") -> str:
    """``<asset>`` children: the atlas texture and material, the plain materials of the hidden collision boxes and
    the mesh of every drawn part."""
    meshes = "".join(f"\n    {_mesh_xml(name, p, body, part, poly)}" for body, part, poly in _drawn_parts(p))
    return (
        '<texture name="fbox_t_atlas" type="2d" file="tex_fbox_atlas.png"/>\n'
        '    <material name="fbox_floor" rgba="0.7 0.6 0.4 1"/>\n'
        '    <material name="fbox_flap" rgba="0.7 0.6 0.4 1"/>\n'
        '    <material name="fbox_atlas" texture="fbox_t_atlas" specular="0.04" shininess="0.05"/>' + meshes
    )


def body_xml(
    p: FoldingBoxParams,
    name: str = "fbox",
    pos: Sequence[float] = (0, 0, 0),
    indent: int = 4,
    root: str = "body",
    free: str = "free",
) -> str:
    """The ``<body>`` fragment: free floor with the six creases. ``pos`` is the floor centre (world).

    Names: the floor body is ``root`` (``body``: the pool convention of ``attach_pool_body``) with free joint
    ``free``; the other bodies ``{name}_{panel}``; collision geoms ``{name}_{panel}`` (``{name}_floor`` is the floor's;
    drawn-only parts ``{name}_m_{panel}_{part}``; hinge joints ``{name}_j_{panel}``; the automatic leaves are bodies
    ``{name}_{key}`` with joints ``{name}_jf_{key}`` (``FOLLOWERS``).
    """
    layout = _layout(p)
    lo = " " * indent
    drawn: dict[str, list[str]] = {}
    for panel, part, outline in _drawn_parts(p):
        if panel in ("lid", "tuck") and part != "panel":
            # The wings and rounded ears are convex die cuts. Use their real outlines for contact.
            drawn.setdefault(panel, []).append(
                f'<geom name="{name}_{panel}_{part}" type="mesh" mesh="{name}_m_{panel}_{part}" '
                f'group="{_COLLISION_GROUP}" mass="{_wing_mass(p, outline):.6g}" friction="{p.friction:.3g} 0.005 0.0001" '
                f'solref="{SOLREF}" solimp="{SOLIMP}" material="fbox_flap"/>'
            )
        drawn.setdefault(panel, []).append(
            f'<geom name="{name}_v_{panel}_{part}" type="mesh" mesh="{name}_m_{panel}_{part}" contype="0" '
            f'conaffinity="0" mass="0" material="fbox_atlas"/>'
        )

    def follower(key: str, depth: int) -> str:
        pos_, axis, _ = _follower_frame(p, key)
        pad = lo + "  " * depth
        geoms = "".join(f"\n{pad}  {g}" for g in drawn.get(key, []))
        children = "".join(follower(c, depth + 1) for c, (parent, _) in FOLLOWERS.items() if parent == key)
        leaf = _follower_frame(p, key)[2][0]
        half = np.ptp(leaf, axis=0) / 2
        head = _box(
            f"{name}_{key}",
            (half[0], half[1], p.board_t / 2),
            leaf.mean(axis=0),
            _leaf_mass(p, key),
            p,
            "fbox_flap",
            hidden=True,
        )
        hold = f' frictionloss="{p.crease_frictionloss / 5:.6g}"' if key.startswith("ridge") else ""
        joint = f'damping="{p.crease_damping:.6g}" armature="{p.crease_armature / 2:.6g}"{hold}'
        return (
            f'\n{pad}<body name="{name}_{key}" pos="{_fmt(pos_)}">'
            f"\n{pad}  {head}"
            f'\n{pad}  <joint name="{name}_jf_{key}" type="hinge" axis="{_fmt(axis)}" {joint}/>'
            f"{geoms}{children}\n{pad}</body>"
        )

    def hinge(panel: str, depth: int) -> str:
        parent, hpos, axis, centre = layout[panel]
        low, high = _hinge_range(panel)
        pad = lo + "  " * depth
        children = "".join(hinge(c, depth + 1) for c in PANELS if c in layout and layout[c][0] == panel)
        children += "".join(follower(c, depth + 1) for c, (parent_, _) in FOLLOWERS.items() if parent_ == panel)
        geoms = "".join(f"\n{pad}  {g.format(n=name)}" for g in [*_geoms(p, panel, centre), *drawn.get(panel, [])])
        return (
            f'\n{pad}<body name="{name}_{panel}" pos="{_fmt(hpos)}">'
            f'\n{pad}  <joint name="{name}_j_{panel}" type="hinge" axis="{_fmt(axis)}" limited="true" '
            f'range="{math.degrees(low):.4f} {math.degrees(high):.4f}" stiffness="{p.crease_stiffness:.6g}" springref="0" '
            f'damping="{p.crease_damping:.6g}" frictionloss="{p.crease_hold(panel):.6g}" '
            f'armature="{p.crease_armature:.6g}" solreffriction="0.01 1" solimpfriction="0.9999 0.9999 0.001"/>'
            f"{geoms}{children}\n{pad}</body>"
        )

    top = "".join(hinge(c, 1) for c in HINGES if layout[c][0] == "floor")
    return (
        f'<body name="{root}" pos="{_fmt(pos)}">\n{lo}  <freejoint name="{free}"/>\n'
        f"{lo}  {_geom(p, 'floor', (0, 0, 0)).format(n=name)}"
        + "".join(f"\n{lo}  {g}" for g in drawn.get("floor", []))
        + f"{top}\n{lo}</body>"
    )


def equality_xml(p: FoldingBoxParams, name: str = "fbox", indent: int = 2) -> str:
    """The six snap locks (inactive joint equalities holding each crease at 90 degrees) and the always-active
    couplings that make every automatic leaf follow its driving crease."""
    lo = " " * indent
    rows = [
        f'{lo}  <joint name="{name}_lock_{h}" joint1="{name}_j_{h}" polycoef="{FOLDED:.7f} 0 0 0 0" '
        f'solref="0.02 1" active="false"/>'
        for h in HINGES
    ]
    for key, (_, drive) in FOLLOWERS.items():
        if "flap" in key:  # corner flaps follow their wall
            rows.append(
                f'{lo}  <joint name="{name}_follow_{key}" joint1="{name}_jf_{key}" joint2="{name}_j_{drive}" '
                f'polycoef="0 1 0 0 0" solref="0.02 1"/>'
            )
        elif key.startswith("inner"):  # the two creases of the ridge turn together
            rows.append(
                f'{lo}  <joint name="{name}_follow_{key}" joint1="{name}_jf_{key}" '
                f'joint2="{name}_jf_ridge{key[5:]}" polycoef="0 1 0 0 0" solref="0.01 1"/>'
            )
        else:  # ridge: held flat while the side wall is folded; the lock (tab in its slot) once pushed over
            rows.append(
                f'{lo}  <joint name="{name}_flat_{key}" joint1="{name}_jf_{key}" polycoef="0 0 0 0 0" solref="0.01 1"/>'
            )
            rows.append(
                f'{lo}  <joint name="{name}_rolled_{key}" joint1="{name}_jf_{key}" polycoef="{FOLDED:.7f} 0 0 0 0" '
                f'solref="0.03 1" active="false"/>'
            )
    return f"{lo}<equality>\n" + "\n".join(rows) + f"\n{lo}</equality>"


def contact_xml(name: str = "fbox", indent: int = 2, root: str = "body") -> str:
    """Excludes every pair of panels: they collide with the world and the grippers only."""
    lo = " " * indent
    bodies = [root] + [f"{name}_{c}" for c in (*PANELS[1:], *FOLLOWERS)]
    pairs = "\n".join(f'{lo}  <exclude body1="{a}" body2="{b}"/>' for a, b in combinations(bodies, 2))
    return f"{lo}<contact>\n{pairs}\n{lo}</contact>"


def physics_reference(p: FoldingBoxParams, name: str = "fbox") -> dict:
    """Record the bare floor and v0 hinge sleep lengths independently of the new die cuts."""
    import mujoco

    xml = (
        f"<mujoco><worldbody><body name='b'><freejoint/>{_geom(p, 'floor', (0, 0, 0)).format(n=name)}</body>"
        "</worldbody><asset><material name='fbox_floor'/><material name='fbox_flap'/></asset></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    # Compile the original untrimmed outlines once at asset build time for this board size.
    meshes = "".join(_mesh_xml(name, p, *part, sleep_reference=True) for part in _drawn_parts(p, sleep_reference=True))
    reference = mujoco.MjModel.from_xml_string(
        f"<mujoco><asset>{meshes}<material name='fbox_atlas'/><material name='fbox_floor'/>"
        f"<material name='fbox_flap'/></asset><worldbody>{body_xml(p, name)}</worldbody></mujoco>"
    )
    lengths = {
        reference.joint(i).name: float(reference.dof_length[reference.jnt_dofadr[i]])
        for i in range(reference.njnt)
        if reference.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    }
    return {"sleep_length": float(model.dof_length[3]), "mass_kg": round(p.total_mass, 6), "hinge_lengths": lengths}


def box_mjcf(asset_dir: Path, parameters: Mapping | None = None, name: str = "fbox") -> Path:
    """Write ``model.xml``, the textures and ``physics.json`` to ``asset_dir`` (floor centre at z = board_t / 2)."""
    p = params_from_dict(parameters) if parameters else FoldingBoxParams()
    asset_dir.mkdir(parents=True, exist_ok=True)
    write_textures(asset_dir, p)
    (asset_dir / "physics.json").write_text(json.dumps(physics_reference(p, name), indent=2) + "\n")
    xml = f"""<mujoco model="folding_box">
  <compiler angle="degree" texturedir="."/>
  <asset>
    {asset_xml(p)}
  </asset>
  <worldbody>
    {body_xml(p, name, (0, 0, p.board_t / 2))}
  </worldbody>
{contact_xml(name)}
{equality_xml(p, name)}
</mujoco>
"""
    path = asset_dir / "model.xml"
    path.write_text(xml)
    return path


def build_box_asset(parameters: dict, directory: Path) -> None:
    box_mjcf(directory, parameters)


def box_asset(params: FoldingBoxParams | None = None, *, model_dir: str = MODEL_DIR) -> Path:
    """Path of the model (packaged if it matches, else a content-addressed cached build)."""
    parameters = box_parameters(params)
    return resolve_model(model_dir, parameters, lambda d: build_box_asset(parameters, d))


# ------------------------------------------------------------------------------------------------------- the judge


@dataclass(frozen=True)
class FoldJudgement:
    walls_up: tuple[bool, bool, bool, bool]  # end_pos, end_neg, front, back at 90 degrees within judge_tol
    lid_closed: bool  # lid horizontal over the walls (90 degrees on a standing back wall)
    tuck_in: bool  # tuck down at 90 degrees inside the front wall
    folded: bool  # all four walls up: an open box
    closed: bool  # folded, lid closed and tucked
    progress: float  # 0 (flat) .. 1 (closed): mean of the clipped crease angles / 90 degrees


def _angles(angles: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
    if isinstance(angles, Mapping):
        return {h: float(angles[h]) for h in HINGES}
    if len(angles) != len(HINGES):
        raise ValueError(f"expected {len(HINGES)} crease angles in the order {HINGES}")
    return {h: float(a) for h, a in zip(HINGES, angles, strict=True)}


def judge_fold(angles: Mapping[str, float] | Sequence[float], tol: float = FoldingBoxParams.judge_tol) -> FoldJudgement:
    """Pure judge of the box from its six crease angles (rad; mapping by panel name or sequence in ``HINGES`` order).

    ``folded``: the four walls are within ``tol`` of 90 degrees. ``closed``: folded, and the lid is within ``tol`` of
    90 degrees (horizontal) and the tuck within ``tol`` of 90 degrees. Folding a wall the wrong way or overfolding it
    past ``tol`` does not count.
    """
    a = _angles(angles)
    near = {h: abs(a[h] - FOLDED) <= tol for h in HINGES}
    walls = tuple(near[w] for w in WALLS)
    folded = all(walls)
    lid, tuck = near["lid"] and near["back"], near["tuck"]
    progress = float(np.mean([np.clip(a[h] / FOLDED, 0.0, 1.0) for h in HINGES]))
    return FoldJudgement(walls, lid, tuck, folded, folded and lid and tuck, progress)  # type: ignore[arg-type]


# ------------------------------------------------------------------------- state: jitter, locks, snapshot


@dataclass(frozen=True)
class BlankPose:
    """Pose of the dropped blank: floor position/yaw on the table and the resting angle of every crease."""

    x: float
    y: float
    yaw: float
    angles: tuple[float, ...]  # in ``HINGES`` order

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "yaw": self.yaw, "angles": dict(zip(HINGES, self.angles, strict=True))}


def sample_pose(
    seed: int,
    params: FoldingBoxParams | None = None,
    *,
    xy_range: float = 0.02,
    yaw_range: float = 0.17,
    video_start: bool = False,
) -> BlankPose:
    """Seeded jitter of the flat blank: position +-``xy_range``, yaw +-``yaw_range``, crease lifts 0.5-1.5 x memory_lift
    for the walls and 0..0.5 x for the lid and tuck (cardboard memory: flaps rest slightly raised).

    ``video_start=True`` is the pre-creased blank the task starts with: the back wall stands, the front wall is at
    60-80 degrees (the corner flaps of both follow them inwards), the side walls lie flat and the lid slopes from the
    back wall's top down to the bench behind it: its crease angle is the lid's world angle minus the back wall's, so
    it is negative; the front flap continues the lid."""
    p = params or FoldingBoxParams()
    rng = np.random.default_rng([seed, 4821])
    walls = rng.uniform(0.5, 1.5, len(WALLS)) * p.memory_lift
    rest = rng.uniform(0.0, 0.5, 2) * p.memory_lift
    if video_start:  # pre-creased: back wall standing, front part way (corner flaps follow), side walls flat
        walls[2] = rng.uniform(math.radians(60), math.radians(80))
        walls[3] = FOLDED  # no gripper can bring it up: the lid hangs on its top edge, too low to be taken
        # the lid slopes from the back wall's top down to the bench, so that the blank stands level on its floor
        slope = math.asin(p.wall_h * math.sin(walls[3]) / (p.lid_len + p.tuck_len))
        rest[0] = -walls[3] - slope + rng.uniform(0.0, 0.02)
        rest[1] = rng.uniform(0.0, 0.02)
    return BlankPose(
        float(rng.uniform(-xy_range, xy_range)),
        float(rng.uniform(-xy_range, xy_range)),
        float(rng.uniform(-yaw_range, yaw_range)),
        tuple(float(v) for v in (*walls, *rest)),
    )


class FoldingBoxHandles:
    """Resolved ids of one box inside a compiled model. ``prefix`` is the attach prefix (``"box/"``) or empty."""

    def __init__(self, model, prefix: str = "", name: str = "fbox", root: str = "body", free: str = "free") -> None:
        import mujoco

        self.prefix = prefix
        self.free_adr = int(model.joint(f"{prefix}{free}").qposadr[0])
        self.free_dof = int(model.joint(f"{prefix}{free}").dofadr[0])
        self.qpos = {h: int(model.joint(f"{prefix}{name}_j_{h}").qposadr[0]) for h in HINGES}
        self.dof = {h: int(model.joint(f"{prefix}{name}_j_{h}").dofadr[0]) for h in HINGES}
        followers = {k: model.joint(f"{prefix}{name}_jf_{k}") for k in FOLLOWERS}
        self.follower_qpos = {k: int(j.qposadr[0]) for k, j in followers.items()}
        self.follower_dof = {k: int(j.dofadr[0]) for k, j in followers.items()}
        eq = mujoco.mjtObj.mjOBJ_EQUALITY
        self.eq = {h: int(mujoco.mj_name2id(model, eq, f"{prefix}{name}_lock_{h}")) for h in HINGES}
        self.body = {
            c: int(model.body(f"{prefix}{root}" if c == "floor" else f"{prefix}{name}_{c}").id) for c in PANELS
        }
        if min(self.eq.values()) < 0:
            raise ValueError("the model has no lock equalities (attach lost its <equality>?)")


def joint_angles(data, h: FoldingBoxHandles) -> dict[str, float]:
    return {k: float(data.qpos[a]) for k, a in h.qpos.items()}


def lock_flags(data, h: FoldingBoxHandles) -> dict[str, bool]:
    return {k: bool(data.eq_active[i]) for k, i in h.eq.items()}


def lock_rule(angles: Mapping[str, float], locked: Mapping[str, bool], tol: float) -> dict[str, bool]:
    """Which creases may lock now (pure): the engagement rule of the snap model (see the module docstring)."""
    near = {k: abs(angles[k] - FOLDED) <= tol for k in HINGES}
    long_walls = locked["front"] and locked["back"]
    return {
        "end_pos": near["end_pos"] and long_walls,
        "end_neg": near["end_neg"] and long_walls,
        "front": near["front"],
        "back": near["back"],
        "tuck": near["tuck"] and near["lid"] and locked["front"],
        "lid": near["lid"] and locked["tuck"] and locked["back"],
    }


def update_locks(data, h: FoldingBoxHandles, tol: float = FoldingBoxParams.lock_tol) -> list[str]:
    """Engage (latch) every lock whose rule is met; returns the names engaged by this call. Call after each step."""
    angles, locked = joint_angles(data, h), lock_flags(data, h)
    # evaluate in dependency order, so that one call can cascade (front and back -> side walls -> tuck -> lid)
    engaged: list[str] = []
    for _ in range(3):
        for k, ok in lock_rule(angles, locked, tol).items():
            if ok and not locked[k]:
                data.eq_active[h.eq[k]] = 1
                locked[k] = True
                engaged.append(k)
    return engaged


def release_locks(data, h: FoldingBoxHandles) -> None:
    for i in h.eq.values():
        data.eq_active[i] = 0


def set_pose(model, data, h: FoldingBoxHandles, pose: BlankPose, table_z: float = 0.0, params=None) -> None:
    """Place the blank flat on a table of height ``table_z`` with the given pose and crease angles (no forward)."""
    p = params or FoldingBoxParams()
    a = h.free_adr
    data.qpos[a : a + 3] = (pose.x, pose.y, table_z + p.board_t / 2)
    data.qpos[a + 3 : a + 7] = (math.cos(pose.yaw / 2), 0.0, 0.0, math.sin(pose.yaw / 2))
    data.qvel[h.free_dof : h.free_dof + 6] = 0
    for k, ang in zip(HINGES, pose.angles, strict=True):
        data.qpos[h.qpos[k]] = ang
        data.qvel[h.dof[k]] = 0
    for key, (_, drive) in FOLLOWERS.items():
        data.qpos[h.follower_qpos[key]] = pose.angles[HINGES.index(drive)] if drive in ("front", "back") else 0.0
        data.qvel[h.follower_dof[key]] = 0
    release_locks(data, h)


def snapshot(model, data, h: FoldingBoxHandles, tol: float = FoldingBoxParams.judge_tol) -> dict:
    """Privileged state: floor pose, crease angles, lock flags, per-panel centre positions and the judgement."""
    angles = joint_angles(data, h)
    j = judge_fold(angles, tol)
    return {
        "floor_pos": [float(v) for v in data.xpos[h.body["floor"]]],
        "floor_quat": [float(v) for v in data.xquat[h.body["floor"]]],
        "angles": angles,
        "locked": lock_flags(data, h),
        "panel_pos": {c: [float(v) for v in data.xpos[b]] for c, b in h.body.items()},
        "walls_up": list(j.walls_up),
        "folded": j.folded,
        "closed": j.closed,
        "progress": j.progress,
    }


def state_vector(data, h: FoldingBoxHandles) -> np.ndarray:
    """Compact state (floor pose 7, six angles) for determinism checks."""
    return np.concatenate([data.qpos[h.free_adr : h.free_adr + 7], [data.qpos[a] for a in h.qpos.values()]])
