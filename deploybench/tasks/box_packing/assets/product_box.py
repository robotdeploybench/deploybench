"""Retail product box of ``BoxPacking-v0``: a flat printed carton sleeve on a green plastic tray.

One free rigid body. Collision is a single box (stable, cheap, no jitter), hidden (geom group 3). What is seen
is one drawn mesh inside that box (visual only, artistic, not measured: nothing comes from footage pixels, and
the artwork has no text or brand): the printed card sleeve with its folds eased to ``SLEEVE_RADIUS``, and at the
operator's end the plastic tray, a little smaller than the sleeve it slides into and rounded like a moulded part
(``TRAY_INSET``, ``TRAY_RADIUS``); the mouth of the sleeve shows the pale cut edge of the card. Body frame:
origin at the box centre, local ``y`` along the length (the tray end at -y), local ``x`` across the
width, local ``z`` through the thickness (main artwork on +z).

As in episode 163 the information side faces up: a barcode sticker, installation diagram, specifications
and a narrow green wrap. The hanger slot is open through the moulding. Its cut edges and the sleeve lip
catch the light in the wrist cameras. Generic artwork, with no source pixels or brand.

The six faces are painted in millimetres, each on a large square and averaged down, and laid side
by side in one image (``tex_box.png``, ``ATLAS_PX_MM`` pixels per millimetre on every face, so the print is as
sharp along the box as across it). Every triangle of the mesh takes the tile of the face it looks at most, so the
print runs on round the eased edges (``packing_mesh.atlas_uv``). Seen from outside, the top (+z) and the bottom
have image up = +y, the two long sides image up = +y, the two ends image up = +z.

Dimensions are assumptions (evidence level in ``tasks/box_packing/params.py``): the footage has no
metric scale; hand-scale estimates give about 45 mm wide, 185 mm long and 28 mm thick.

The drawn mesh lies inside the collision box and touches its six faces
(``tests/unit/test_box_packing_look.py``); ``physics.json`` records MuJoCo's sleep length of the bare box and the
scene builder pins it, so the look can change without touching the dynamics
(``tests/integration/test_visual_independence_box.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.box_packing.assets import packing_mesh as pm
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.packing_paint import Face as _Face

DESIGN = "box-7"  # part of the asset parameters, so that cached older designs are rebuilt
TRAY_LENGTH = 0.022  # m, visible green tray end
SLEEVE_RADIUS = 0.0012  # m, the folded edges of the card sleeve
TRAY_INSET = 0.0010  # m, the tray is this much smaller than the sleeve on each side (it slides into it)
TRAY_RADIUS = 0.0015  # m, the moulded tray's edges
TRAY_LAP = 0.004  # m of tray hidden inside the sleeve
ATLAS_PX_MM = 8  # pixels per millimetre of every face in the atlas
GUTTER = 8  # px between tiles (each tile's border is repeated into half of it, against bleeding)
_HI = 2048  # faces are drawn on a square of this side and averaged down to their tile
CARD_EDGE = (0.80, 0.78, 0.72)  # the cut edge of the sleeve's card (white-lined board)


def box_parameters(width: float, length: float, thickness: float, mass: float, friction: float) -> dict:
    return {
        "width": width,
        "length": length,
        "thickness": thickness,
        "mass": mass,
        "friction": friction,
        "design": DESIGN,
    }


def _tile(arr: np.ndarray, w_mm: float, h_mm: float, seed: int) -> np.ndarray:
    """A square drawing averaged down to its tile (``w_mm`` x ``h_mm`` at ``ATLAS_PX_MM``), with a fine print grain."""
    from PIL import Image

    size = (round(w_mm * ATLAS_PX_MM), round(h_mm * ATLAS_PX_MM))
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).resize(size, Image.LANCZOS)
    out = np.asarray(img, dtype=float) / 255.0
    rng = np.random.default_rng(seed)
    shape = out.shape[:2]
    fine = (max(2, shape[0] // 20), max(2, shape[1] // 20))
    n = surfaces.noise(rng, shape, fine) + 0.5 * surfaces.noise(rng, shape, (fine[0] * 4, fine[1] * 4))
    return np.clip(out * (1 + 0.02 * n)[..., None], 0, 1)


CHARCOAL = (61, 67, 76)  # printed sleeve (the boxes in the clips are dark charcoal)
GREEN = (55, 211, 74)  # the plastic hanger tab
GREEN_DARK = (21, 107, 35)
WHITE = (240, 242, 238)
INK = (34, 36, 40)


def _text_lines(f: _Face, rng: np.random.Generator, u0: float, u1: float, v0: float, n: int, pitch: float, colour):
    """Rows of "text": short bars of random length (abstract, no letters)."""
    for k in range(n):
        v = v0 + k * pitch
        u = u0
        while u < u1 - 2:
            word = float(rng.uniform(1.5, 6.0))
            f.rect(u, v, min(u + word, u1), v + pitch * 0.45, fill=colour)
            u += word + float(rng.uniform(0.8, 1.6))


def _label(f: _Face, u: float, v: float) -> None:
    """Thermal stock with a synthetic bar pattern, quiet margins and a batch strip."""
    f.rect(u, v, u + 20, v + 13, fill=WHITE)
    x = u + 1.5
    for k, modules in enumerate((2, 1, 1, 3, 1, 1, 3, 1, 2, 3, 1, 1, 1, 2, 1, 2, 3, 1, 1, 1, 2, 1, 1, 2, 2)):
        if k % 2 == 0:
            f.rect(x, v + 1.4, x + modules * 0.41, v + 9, fill=INK)
        x += modules * 0.41
    for i in range(12):
        x = u + 2 + 1.35 * i
        f.rect(x, v + 10, x + 0.8, v + 11.5, fill=(80, 83, 84))


def _top(length_mm: float, width_mm: float, tray_mm: float) -> np.ndarray:
    """Information panel, laid out at print scale. The bottom strip continues onto the tray."""
    rng = np.random.default_rng(41)
    f = _Face(width_mm, length_mm, CHARCOAL, _HI)
    sleeve = length_mm - tray_mm
    grey = (169, 179, 188)
    f.rect(width_mm - 1.5, 0, width_mm, sleeve, fill=GREEN)
    _label(f, 4, 4)
    _text_lines(f, rng, 26, 41, 5, 5, 2.3, grey)
    # Crossed-out wheeled bin, polarity mark and double square on the ratings strip.
    f.line([(6, 22), (7, 29), (11, 29), (12, 22), (6, 22)], grey, 0.38)
    for a, b in ((5, 13), (13, 5)):
        f.line([(a, 21), (b, 30)], grey, 0.4)
    f.rect(6, 31, 12, 32, fill=grey)
    for r in (2, 4):
        f.rect(20 - r, 26 - r, 20 + r, 26 + r, outline=grey, width=6)
    for x in (29, 39):
        f.ellipse(x - 2, 24, x + 2, 28, outline=grey, width=6)
        f.rect(x - 1, 25.8, x + 1, 26.2, fill=grey)
    f.rect(38.8, 25, 39.2, 27, fill=grey)
    f.rect(31, 25.8, 37, 26.2, fill=grey)
    for v, rows in ((36, 6), (56, 6), (107, 5), (125, 5)):
        f.rect(4, v, 15, v + 1, fill=WHITE)
        _text_lines(f, rng, 4, 41, v + 3, rows, 2.3, grey)
        f.rect(4, v + rows * 2.3 + 4, 41, v + rows * 2.3 + 4.4, fill=(110, 121, 133))
    # A line drawing of two connectors and their lead.
    f.rect(4, 77, 41, 103, fill=(62, 69, 80))
    for x, w in ((11, 4.4), (34, 3)):
        f.rounded(x - w, 87, x + w, 95, 0.5, outline=WHITE, width=7)
        f.rect(x - w + 1, 81, x + w - 1, 87, outline=grey, width=6)
        f.rect(x - 1.5, 95, x + 1.5, 97, fill=grey)
    f.line([(11, 97), (11, 99), (12, 100), (33, 100), (34, 99), (34, 97)], grey, 0.85)
    for k in range(3):
        v = sleeve - 21 + k * 5
        f.ellipse(4, v, 7, v + 3, fill=GREEN)
        _text_lines(f, rng, 9, 40, v + 0.5, 1, 3, WHITE)
    f.rect(0, sleeve - 2, width_mm, sleeve, fill=INK)
    f.rect(0, sleeve, width_mm, length_mm, fill=GREEN)
    return f.shade(1.2, 0.18)


def _side(length_mm: float, thickness_mm: float, tray_mm: float) -> np.ndarray:
    """The matching wrap, stock label and short feature panels along the spine."""
    rng = np.random.default_rng(42)
    sleeve = length_mm - tray_mm
    f = _Face(thickness_mm, length_mm, CHARCOAL, _HI)
    _label(f, 4, 6)
    f.rect(0, 0, 1.4, sleeve, fill=GREEN)
    for v in (25, 51, 77):
        f.ellipse(4, v, 10, v + 6, outline=GREEN, width=12)
        f.rect(12, v + 2, 23, v + 4, fill=WHITE)
        _text_lines(f, rng, 4, thickness_mm - 3, v + 9, 5, 2.4, (156, 165, 174))
    f.rect(0, sleeve - 9, thickness_mm, sleeve - 6, fill=GREEN)
    f.rect(0, sleeve, thickness_mm, length_mm, fill=GREEN)
    f.rect(0, sleeve, thickness_mm, sleeve + 1.5, fill=GREEN_DARK)
    return f.shade(1.2, 0.2)


def _end_sleeve(width_mm: float, thickness_mm: float) -> np.ndarray:
    f = _Face(width_mm, thickness_mm, CHARCOAL, _HI)
    _label(f, 5, 7)
    f.rect(0, 1, width_mm, 2, fill=INK)
    f.rect(width_mm - 3, 0, width_mm, thickness_mm, fill=GREEN)
    _text_lines(f, np.random.default_rng(43), 27, width_mm - 4, 8, 4, 3, WHITE)
    return f.shade(1.2, 0.18)


def _end_tray(width_mm: float, thickness_mm: float) -> np.ndarray:
    """Recessed centre and ejector marks on the moulded crossbar."""
    f = _Face(width_mm, thickness_mm, GREEN, _HI)
    f.rounded(4, 5, width_mm - 4, thickness_mm - 5, 2, fill=GREEN_DARK)
    f.rounded(5, 6, width_mm - 5, thickness_mm - 5, 2, fill=(35, 150, 46))
    for x in (9, width_mm - 9):
        f.ellipse(x - 2, 12, x + 2, 16, outline=GREEN_DARK, width=12)
    return f.shade(1.4, 0.25)


def _bottom(length_mm: float, width_mm: float, tray_mm: float) -> np.ndarray:
    """Back of the box: charcoal with grey text blocks and the green tab (image as seen from below)."""
    rng = np.random.default_rng(44)
    sleeve = length_mm - tray_mm
    f = _Face(width_mm, length_mm, (66, 70, 76), _HI)
    _text_lines(f, rng, 4, width_mm - 4, 8, 20, 3.4, (128, 134, 142))
    f.rect(4, 82, width_mm - 4, 112, fill=(84, 88, 96))
    _text_lines(f, rng, 6, width_mm - 6, 86, 7, 3.6, (150, 156, 164))
    f.rect(0, sleeve, width_mm, length_mm, fill=GREEN)
    return f.shade(1.4, 0.12)


def _sleep_length(shell_xml: str) -> float:
    """MuJoCo's rotational ``dof_length`` of the bare collision box (the sleep test's length scale)."""
    import mujoco

    return float(mujoco.MjModel.from_xml_string(shell_xml).dof_length[3])


def _atlas(w: float, ln: float, t: float, tray: float) -> tuple[np.ndarray, dict]:
    """The six painted faces side by side (sizes in mm) and each face's tile ``(rect, up_axis, up_sign)`` for
    ``packing_mesh.atlas_uv``; a seventh, plain tile is the cut edge of the card."""
    # For smaller boxes scale the label artwork to fit. Its layout is drawn in
    # millimetres on a 45 x 185 x 28 mm package and needs room for its end labels.
    art_w, art_l, art_t = max(w, 45.0), max(ln, 185.0), max(t, 28.0)
    art_l = max(art_l, 160 / (1 - tray / ln))
    art_tray = tray * (art_l / ln)
    faces = {  # (axis, sign): (drawing, width mm, height mm, up axis, grain seed)
        (2, 1): (_top(art_l, art_w, art_tray), w, ln, 1, 7),
        (2, -1): (_bottom(art_l, art_w, art_tray), w, ln, 1, 11),
        (0, 1): (_side(art_l, art_t, art_tray), t, ln, 1, 8),
        (0, -1): (_side(art_l, art_t, art_tray), t, ln, 1, 8),
        (1, 1): (_end_sleeve(art_w, art_t), w, t, 2, 9),
        (1, -1): (_end_tray(art_w, art_t), w, t, 2, 10),
    }
    px = ATLAS_PX_MM
    long_w = [round(faces[k][1] * px) for k in ((2, 1), (2, -1), (0, 1), (0, -1))]
    end_w, end_h = round(w * px), round(t * px)
    width = sum(long_w) + end_w + 6 * GUTTER
    height = max(round(ln * px) + 2 * GUTTER, 3 * end_h + 4 * GUTTER)
    img = np.ones((height, width, 3)) * (np.array(CHARCOAL) / 255.0)
    tiles: dict = {}

    def put(key, arr: np.ndarray, x: int, y: int, up_axis: int | None) -> None:
        h, wd = arr.shape[:2]
        pad = GUTTER // 2
        img[y - pad : y + h + pad, x - pad : x + wd + pad] = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        tiles[key] = ((x / width, y / height, (x + wd) / width, (y + h) / height), up_axis, 0 if up_axis is None else 1)

    x = GUTTER
    for key, wd in zip(((2, 1), (2, -1), (0, 1), (0, -1)), long_w, strict=True):
        drawing, w_mm, h_mm, up_axis, seed = faces[key]
        put(key, _tile(drawing, w_mm, h_mm, seed), x, GUTTER, up_axis)
        x += wd + GUTTER
    y = GUTTER
    for key in ((1, 1), (1, -1)):
        drawing, w_mm, h_mm, up_axis, seed = faces[key]
        put(key, _tile(drawing, w_mm, h_mm, seed), x, y, up_axis)
        y += end_h + GUTTER
    put("card_edge", np.ones((end_h, end_w, 3)) * CARD_EDGE, x, y, None)
    return img, tiles


def box_look(width: float, length: float, thickness: float, tiles: dict) -> pm.Solid:
    """The drawn box: the card sleeve and the smaller, rounder tray end, inside the collision box."""
    size = (width, length, thickness)
    tray_length = min(TRAY_LENGTH, length / 2)
    sleeve_len = length - tray_length
    tray_inset = min(TRAY_INSET, min(width, thickness) / 8)
    sleeve_tiles = {**tiles, (1, -1): tiles["card_edge"]}  # the sleeve's mouth shows the cut card
    sleeve_tiles.pop("card_edge")
    tray_tiles = {k: v for k, v in tiles.items() if k != "card_edge"}
    look = pm.Solid()
    look.add(
        pm.rounded_box((width, sleeve_len, thickness), SLEEVE_RADIUS, 2),
        pos=(0, tray_length / 2, 0),
        uv=pm.atlas_uv(size, sleeve_tiles),
    )
    # The bright tab in E163 projects from the top of a moulded green end cap.
    # A slotted plate, not a painted triangle: oblique views see the tray beneath.
    tw, th = width - 2 * tray_inset, thickness - 2 * tray_inset
    lap = min(TRAY_LAP, sleeve_len / 2)
    y = -length / 2
    tray_tiles[1, 1] = tray_tiles[1, -1]
    tray_uv = pm.atlas_uv(size, tray_tiles)
    reach = 0.76 * tray_length
    depth = tray_length + lap - reach
    look.add(
        pm.rounded_box((tw, depth, th), TRAY_RADIUS, 2),
        (0, y + reach + depth / 2, 0),
        uv=tray_uv,
    )
    # Two halves of the tab surround the tapered hole. The flat trailing edge is
    # formed by the cap itself. Coordinates are fractions of tab width and reach.
    half = np.array(
        [
            (0, 0),
            (0.45, 0),
            (0.49, 0.04),
            (0.5, 0.13),
            (0.5, 1.15),
            (0.29, 1.15),
            (0.29, 0.84),
            (0.27, 0.77),
            (0.05, 0.43),
            (0, 0.41),
        ]
    ) * (tw, reach)
    gauge = min(0.0032, th / 4)
    for outline in (half, half[::-1] * (-1, 1)):
        look.add(pm.prism(outline, gauge), (0, y, th / 2 - gauge / 2 - 0.0002), uv=tray_uv)
    return look


def box_mjcf(
    asset_dir: Path,
    width: float,
    length: float,
    thickness: float,
    mass: float,
    friction: float,
    name: str = "product_box",
    design: str = DESIGN,
) -> Path:
    """The box MJCF with its texture, its drawn mesh and ``physics.json``, written to ``asset_dir``."""
    if design != DESIGN:
        raise ValueError(f"unknown box design {design!r}")
    if min(width, length, thickness, mass) <= 0 or length < width:
        raise ValueError("box dimensions and mass must be positive, the length at least the width")
    asset_dir.mkdir(parents=True, exist_ok=True)
    w, ln, t, tray = width * 1000, length * 1000, thickness * 1000, min(TRAY_LENGTH, length / 2) * 1000
    atlas, tiles = _atlas(w, ln, t, tray)
    surfaces.save_map(asset_dir / "tex_box.png", atlas)
    box_look(width, length, thickness, tiles).write(asset_dir / "box_look.obj")
    hx, hy, hz = width / 2, length / 2, thickness / 2
    shell = (
        f'<geom name="shell" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" mass="{mass:.5f}" '
        f'friction="{friction:.3f} 0.005 0.0001" rgba="0.8 0.8 0.8 1" group="3"/>'
    )
    bare = f'<mujoco><worldbody><body name="body"><freejoint name="free"/>{shell}</body></worldbody></mujoco>'
    (asset_dir / "physics.json").write_text(json.dumps({"sleep_length": _sleep_length(bare)}, indent=2) + "\n")
    xml = f"""<mujoco model="{name}">
  <compiler texturedir="." meshdir="."/>
  <asset>
    <texture name="t_box" type="2d" file="tex_box.png"/>
    <material name="print" texture="t_box" specular="0.25" shininess="0.35"/>
    <mesh name="box_look" file="box_look.obj" inertia="shell"/>
  </asset>
  <worldbody>
    <body name="body">
      <freejoint name="free"/>
      {shell}
      <geom name="vis" type="mesh" mesh="box_look" material="print" contype="0" conaffinity="0" density="0" group="1"/>
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_box_asset(parameters: dict, directory: Path) -> None:
    box_mjcf(directory, **parameters).rename(directory / "model.xml")


def box_asset(
    width: float,
    length: float,
    thickness: float,
    mass: float,
    friction: float,
    *,
    model_dir: str = "objects/product_box/v0",
) -> Path:
    parameters = box_parameters(width, length, thickness, mass, friction)
    return resolve_model(model_dir, parameters, lambda d: build_box_asset(parameters, d))
