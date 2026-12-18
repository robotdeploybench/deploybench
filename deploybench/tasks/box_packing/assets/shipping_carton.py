"""Open corrugated shipping carton of ``BoxPacking-v0``: a static fixture.

Frame: origin at the middle of the carton's footprint on the bench top, ``+x`` along the carton's length
(the boxes' length), ``+y`` across it, ``+z`` up. The inner floor is ``floor_t`` above the origin. The base and
four walls collide (the robot can hit them); the four flaps are visual only (a gripper brushing a flap is
not simulated), so they are opened out of the robot's way: the far flap stands almost upright, the near
flap and the two side flaps (the arms carry boxes over the side walls) are folded out and down until their
edge rests on the bench or the station deck. Raised side flaps were crossed by every carried box. The side
flaps are drawn no longer than needed to rest ``SIDE_FLAP_REACH`` out from the wall: a longer flap would lie
in the finger gaps of the supplies.

Appearance is artistic, not measured. The board is drawn as double-wall corrugated, ``BOARD_T`` thick: the
collision walls (``wall_t``) are hidden and visual walls of the same height share their inner faces and
grow outwards only, so nothing inside the carton changes. A carton is one folded sheet and is drawn as one:
the four vertical corners are folds, rounded outside to the board's thickness (the ``corner`` mesh); every
flap is joined to its wall by a scored fold drawn against the wall's outer face (``score_*`` meshes: a flap
folded down turns over the outer top edge; no gap, nothing floats), and the wall tops wear the fold's stretched
liner, not a cut edge. Only
the free edges and the ends of the flaps are cut: they show three
liners and two wavy mediums with dark flute openings, as on the cartons in the clips. Kraft board with faint
fluting lines, a painted contact shadow in the inner corners and along the floor, the seam of the bottom
flaps along the middle of the floor, handling marks and a generic maker's stamp on the far flap and one side flap,
the bottom tape running up the two end walls, the glued manufacturer's joint at one corner, and on the
operator-side wall a printed panel (arrows, a box symbol, an abstract label; no text, no brand). Every board
has its own cube texture so that the inside, the outside and the edges differ; see ``product_box`` for the
face convention. For a wall along y, ``left``/``right`` are its -x/+x faces with image up = +y; their
columns run bottom to top on the -x face and top to bottom on the +x face.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.box_packing.assets import packing_mesh as pm
from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "carton-6"
FAR_FLAP_DEG = 75.0  # the far flap (+x) stands almost upright, as in the source clips
BOARD_T = 0.007  # m, double-wall board as drawn (walls and flaps; the collision walls stay wall_t thick)
SIDE_FLAP_REACH = 0.075  # m, how far out from the wall the folded side flaps may rest on the bench
HANG_DEG = 78.0  # a folded flap too short to reach the bench hangs at this angle below horizontal
KRAFT_TILE = 0.25  # m of board per repeat of the kraft texture on the corner folds
EDGE_TILE = 0.040  # m of cut edge per texture tile: 5 C flutes (8 mm) and 6 B flutes (6.7 mm)
EDGE_STRIP = 0.0002  # m, thickness of the strips that carry the cut-edge texture
PX = 512
INK = (78, 52, 34)  # printing ink on kraft


def carton_parameters(
    inner_x: float, inner_y: float, wall_h: float, wall_t: float, floor_t: float, flap: float
) -> dict:
    return {
        "inner_x": inner_x,
        "inner_y": inner_y,
        "wall_h": wall_h,
        "wall_t": wall_t,
        "floor_t": floor_t,
        "flap": flap,
        "design": DESIGN,
    }


def _to_face(arr: np.ndarray, w_mm: float, h_mm: float) -> paint.Face:
    from PIL import Image, ImageDraw

    face = paint.Face(w_mm, h_mm, (0, 0, 0), PX)
    face.image = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    face.draw = ImageDraw.Draw(face.image)
    return face


def _gradient(shape: int, dark_first: bool, reach: float, strength: float) -> np.ndarray:
    """1-D ambient-occlusion ramp along an image axis: dark at one end, fading over ``reach`` of the length."""
    t = np.linspace(0, 1, shape)
    if not dark_first:
        t = t[::-1]
    return 1 - strength * np.exp(-t / reach)


def _wall_inner(seed: int, axis: int, dark_first: bool) -> np.ndarray:
    """Inner face: kraft darker near the floor (axis 0 = rows, 1 = columns) and into the corners."""
    img = paint.kraft(seed, PX)
    ramp = _gradient(PX, dark_first, 0.22, 0.50)
    img *= (ramp[:, None] if axis == 0 else ramp[None, :])[..., None]
    other = 1 - axis
    corners = 1 - 0.30 * (np.exp(-np.linspace(0, 1, PX) / 0.06) + np.exp(-np.linspace(1, 0, PX) / 0.06))
    img *= (corners[:, None] if other == 0 else corners[None, :])[..., None]
    return np.clip(img, 0, 1)


def _bottom_tape(face: paint.Face, u, length_mm: float) -> None:
    """The bottom tape running 60 mm up an end wall, centred on it (``u`` maps a height to a column)."""
    a, b = sorted((u(0), u(60)))
    c = length_mm / 2
    face.rect(a, c - 24, b, c + 24, fill=(176, 128, 72))
    face.rect(a, c - 24, b, c - 22.8, fill=(150, 104, 56))
    face.rect(a, c + 22.8, b, c + 24, fill=(150, 104, 56))
    lo, hi = sorted((u(57), u(60)))
    face.rect(lo, c - 24, hi, c + 24, fill=(196, 152, 96))  # the cut end catches the light


def _printed_outer(seed: int, wall_h_mm: float, length_mm: float, bottom_first: bool, panel: bool) -> np.ndarray:
    """Outer face of an end wall: columns = height (bottom first if ``bottom_first``), rows = length."""
    img = paint.kraft(seed, PX)
    face = _to_face(img, wall_h_mm, length_mm)

    def u(z_mm: float) -> float:  # column position of a height above the wall's foot
        return z_mm if bottom_first else wall_h_mm - z_mm

    def band(z0, z1, v0, v1, fill):
        a, b = sorted((u(z0), u(z1)))
        face.rect(a, v0, b, v1, fill=fill)

    rng = np.random.default_rng(seed)
    if panel:
        # printed handling panel (arrows and a box symbol, no text)
        a, b = sorted((u(18), u(72)))
        face.rect(a, 24, b, 130, outline=(46, 44, 42), width=3)
        for k in range(4):
            band(24, 24 + 24 + 4 * (k % 3), 32 + 9 * k, 36 + 9 * k, (52, 50, 48))
        for v0 in (150, 175):  # "this side up" arrows
            a, b = sorted((u(22), u(66)))
            face.polygon([((a + b) / 2, v0), (b, v0 + 14), (a, v0 + 14)], fill=(46, 44, 42))
            face.rect(a + (b - a) * 0.38, v0 + 14, b - (b - a) * 0.38, v0 + 24, fill=(46, 44, 42))
        # an abstract shipping label (white, bars, no text) in the upper part
        band(78, 116, length_mm - 120, length_mm - 30, (234, 234, 228))
        for k in range(4):
            band(84, 84 + 12 + 6 * (k % 2), length_mm - 114 + 12 * k, length_mm - 110 + 12 * k, (60, 60, 60))
        x = length_mm - 112.0
        while x < length_mm - 40:  # barcode on the label
            w = float(rng.uniform(1.2, 3.2))
            band(102, 111, x, x + w, (22, 22, 22))
            x += w + float(rng.uniform(1.2, 3.0))
    _bottom_tape(face, u, length_mm)
    arr = face.array()
    arr *= 1 - 0.05 * paint.noise(rng, arr.shape[:2], (30, 30))[..., None]
    ramp = _gradient(PX, bottom_first, 0.30, 0.20)  # light grime towards the foot
    arr *= ramp[None, :, None]
    return np.clip(arr, 0, 1)


def _side_outer(seed: int, length_mm: float, height_mm: float, joint: bool) -> np.ndarray:
    """Outer face of a long (side) wall: columns along x, rows from the top (image up = +z)."""
    img = paint.kraft(seed, PX)
    if joint:  # the glued manufacturer's joint: a 35 mm lap along one vertical edge, a shade darker
        face = _to_face(img, length_mm, height_mm)
        face.rect(length_mm - 35, 0, length_mm, height_mm, fill=(160, 120, 76))
        face.rect(length_mm - 35.8, 0, length_mm - 35, height_mm, fill=(120, 86, 50))
        img = face.array() * (1 + 0.04 * paint.noise(np.random.default_rng(seed), (PX, PX), (8, 30)))[..., None]
    rows = np.linspace(0, 1, PX)[:, None, None]
    return np.clip(img * (1 - 0.18 * np.exp(-(1 - rows) / 0.25)), 0, 1)


def _floor(seed: int, inner_x_mm: float, inner_y_mm: float, outer_x_mm: float, outer_y_mm: float) -> np.ndarray:
    """Top of the base (columns = x, rows = y): kraft, a shadow along the walls and the seam of the bottom flaps.

    The bottom flaps hinge on the long walls (+-y) and meet along the middle (y = 0); through the 2 mm gap
    between them shows the brown tape that closes the carton underneath.
    """
    img = paint.kraft(seed, PX, 30)
    uu = (np.arange(PX) + 0.5) / PX * outer_x_mm - outer_x_mm / 2
    vv = outer_y_mm / 2 - (np.arange(PX) + 0.5) / PX * outer_y_mm
    ux, vy = np.meshgrid(uu, vv)
    d = np.minimum(inner_x_mm / 2 - np.abs(ux), inner_y_mm / 2 - np.abs(vy))
    img *= (1 - 0.50 * np.exp(-np.clip(d, 0, None) / 28.0))[..., None]
    img *= (1 - 0.22 * np.exp(-np.clip(d, 0, None) / 6.0))[..., None]
    rng = np.random.default_rng(seed)
    # Different sheets are visible on the two sides of the seam. The short flaps
    # underneath emboss the liner at either end, with a pale ridge beside the crease.
    img[vy > 0] *= (0.95, 0.96, 0.98)
    ridge = np.abs(ux) - (inner_x_mm - inner_y_mm) / 2
    img *= (1 - 0.09 * np.exp(-((ridge / 2) ** 2)) + 0.05 * np.exp(-(((ridge - 4) / 3) ** 2)))[..., None]
    seam = vy - 0.6 * paint.noise(rng, (PX, PX), (1, 6))
    gap = np.abs(seam) < 1.1
    img = np.where(gap[..., None], np.array((0.46, 0.30, 0.15)), img)  # the tape seen through the gap
    lip = (np.abs(seam) >= 1.1) & (np.abs(seam) < 2.6)
    img = np.where(lip[..., None], img * 0.72, img)  # shadow of the flap edges
    crease = np.abs(np.abs(vy) - (inner_y_mm / 2 - 1.5)) < 0.8  # where the bottom flaps fold up into the walls
    img = np.where(crease[..., None], img * 0.85, img)
    return np.clip(img, 0, 1)


def _handling_marks(face: paint.Face, u: float, v: float) -> None:
    """Single-colour flexographic print. Up, keep dry and fragile, in 43 mm frames."""
    for i in range(3):
        x = u + i * 49
        face.rect(x, v, x + 43, v + 43, outline=INK, width=2)
    for x in (u + 14, u + 29):
        face.polygon([(x - 7, v + 17), (x, v + 6), (x + 7, v + 17)], INK)
        face.rect(x - 2, v + 16, x + 2, v + 32, fill=INK)
    face.rect(u + 7, v + 34, u + 36, v + 37, fill=INK)
    x = u + 70
    arc = [(x + 16 * np.cos(t), v + 23 - 13 * np.sin(t)) for t in np.linspace(0, np.pi, 20)]
    face.polygon(arc, INK)
    face.line([(x, v + 8), (x, v + 35), (x - 3, v + 37), (x - 6, v + 34)], INK, 3)
    for dx in (-11, -3, 6, 14):
        face.line([(x + dx, v + 4), (x + dx - 2, v + 9)], INK, 2)
    x = u + 119
    face.polygon([(x - 12, v + 7), (x + 12, v + 7), (x + 9, v + 20), (x, v + 26), (x - 9, v + 20)], INK)
    face.rect(x - 2, v + 24, x + 2, v + 35, fill=INK)
    face.rect(x - 10, v + 34, x + 10, v + 37, fill=INK)


def _flap_face(seed: int, along_mm: float, out_mm: float, *, printed: bool = False) -> np.ndarray:
    """Inside liner with compression scores, tool marks and a slight crushed edge at the root."""
    face = _to_face(paint.kraft(seed, PX, 52), along_mm, out_mm)
    if printed:
        _handling_marks(face, 23, 27)
        paint.stamp(face, along_mm - 85, 18, 54, 64, INK)
    return _scored_liner(face, seed)


def _scored_liner(face: paint.Face, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u, v = paint.plane_coords(PX, (0, face.w), (0, face.h))
    # Parallel impressions from the crease wheel, feathered on the crushed side.
    wrinkle = paint.noise(rng, (PX, PX), (3, 50))
    dist = v + 0.7 * wrinkle
    shade = 1 - 0.23 * np.exp(-v / 13) - 0.19 * np.exp(-(((dist - 6) / 1.6) ** 2))
    shade += 0.10 * np.exp(-(((dist - 8) / 1.4) ** 2))
    shade *= 1 - 0.16 * np.exp(-np.minimum(u, face.w - u) / 5)
    return np.clip(face.array() * (shade + 0.018 * wrinkle)[..., None], 0, 1)


def _fold(rows: int, cols: int, seed: int) -> np.ndarray:
    """One tile of a scored fold seen from above (rows across the board, columns along the fold): the liner
    stretched pale over the crushed board, a dark crease where the flap turns away, fine cracks across."""
    rng = np.random.default_rng(seed)
    t = ((np.arange(rows) + 0.5) / rows)[:, None]
    img = np.ones((rows, cols, 3)) * (0.70, 0.54, 0.35)
    img *= (1 + 0.10 * np.exp(-(((t - 0.5) / 0.22) ** 2)) - 0.30 * np.exp(-(((1 - t) / 0.10) ** 2)))[..., None]
    img *= (1 - 0.14 * np.exp(-((t / 0.08) ** 2)))[..., None]
    wrap = np.concatenate([np.arange(cols // 2), np.arange(cols - cols // 2)[::-1]])[None, :] / (cols / 2)
    cracks = paint.noise(rng, (rows, cols), (3, 64)) * wrap  # fades at both ends: the tile repeats without a seam
    img *= (1 - 0.06 * paint.smooth(0.3, 1.0, cracks))[..., None]
    return np.clip(img, 0, 1)


def folded_angle(top: float, board: float, flap: float) -> float:
    """Elevation (negative: below horizontal) of a flap folded out and down against the outer face of its wall
    (``flap_root``), so that its free edge rests on the bench ``top`` below; one too short to reach hangs at
    ``HANG_DEG``."""
    lo, hi = math.radians(5.0), math.radians(HANG_DEG)

    def gap(a: float) -> float:  # height of the free edge's lower corner above the bench
        return top - board / math.cos(a) - flap * math.sin(a)

    if gap(hi) > 0:
        return -hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return -lo


def flap_root(e: float, board: float) -> tuple[float, float]:
    """Where the middle of a flap's root lies, (out from the wall's inner face, above the wall top), for a flap
    at elevation ``e``. A folded one (e < 0) lies wholly outside the wall: the lower corner of its root touches
    the wall's outer face and its upper face, produced, meets the wall's outer top edge. A raised one (e > 0)
    starts 1.7 boards out, clear of a box whose end rides over the wall top while it is lowered (seen in expert
    runs). ``score_outline`` is the board between the wall and that root."""
    if e > 0:
        return 1.7 * board, 0.0
    a = -e
    return board + math.sin(a) * board / 2, -board / math.cos(a) + math.cos(a) * board / 2


def score_outline(e: float, board: float) -> np.ndarray:
    """Section (out from the wall's inner face, above the wall top; counter-clockwise) of the scored fold that
    joins a wall to its flap: it starts at the wall's outer top edge, lies against the wall's outer face (outside
    everything that collides) and ends on the flap's root, so wall, fold and flap are one sheet."""
    out, up = flap_root(e, board)
    normal = np.array([-math.sin(e), math.cos(e)]) * board / 2  # from the flap's middle to its upper/inner face
    upper, lower = np.array([out, up]) + normal, np.array([out, up]) - normal
    if e > 0:
        return np.array([(board, 0.0), (board, -1.2 * board), lower, upper])
    return np.array([(board, 0.0), lower, upper])


def score_fold(outline: np.ndarray, outward: np.ndarray, origin: np.ndarray, length: float) -> tuple[pm.Shape, dict]:
    """``score_outline`` extruded along a wall: ``outward`` is the wall's horizontal outward direction, ``origin``
    the middle of its inner top edge (carton frame). Returns the shape and how to place it."""
    o = np.asarray(outward, float)
    rot = np.column_stack([o, (0.0, 0.0, 1.0), np.cross(o, (0.0, 0.0, 1.0))])
    return pm.prism(outline, length), {"pos": origin, "rot": rot}


def corner_fold(board: float, height: float) -> pm.Shape:
    """A vertical corner of the carton (the +x +y one, its inside corner at the origin): the board folded
    round, a quarter circle outside."""
    arc = [(board * math.cos(a), board * math.sin(a)) for a in np.linspace(0.0, math.pi / 2, 7)]
    return pm.plate(np.array([(0.0, 0.0), *arc]), height)


def _q_axis(axis: str, angle: float) -> list[float]:
    h = angle / 2
    return {"x": [math.cos(h), math.sin(h), 0.0, 0.0], "y": [math.cos(h), 0.0, math.sin(h), 0.0]}[axis]


def _quat_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _mat_quat(r: np.ndarray) -> np.ndarray:
    """wxyz of a rotation matrix (Shepperd's method), sign fixed so that w >= 0."""
    tr = np.trace(r)
    if tr > 0:
        s = 2 * math.sqrt(tr + 1)
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (r[k, j] - r[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (r[j, i] + r[i, j]) / s
        q[1 + k] = (r[k, i] + r[i, k]) / s
    q = np.asarray(q)
    return q if q[0] >= 0 else -q


def _edge_strip(
    name: str, centre, along, across, half_len: float, half_t: float, material: str = "edge"
) -> tuple[str, int]:
    """A thin strip over an edge: its +z face carries a tiled texture (columns along ``along``, one tile across
    ``across``, the board's thickness): the flutes of a cut edge, or the scored ``fold`` of a wall top.
    Returns the geom and its repeat count."""
    a, b = np.asarray(along, float), np.asarray(across, float)
    r = np.column_stack([a, b, np.cross(a, b)])
    n = max(1, round(2 * half_len / EDGE_TILE))
    q = " ".join(f"{v:.6f}" for v in _mat_quat(r))
    c = " ".join(f"{v:.5f}" for v in np.asarray(centre, float) + r[:, 2] * EDGE_STRIP / 2)
    geom = (
        f'<geom name="{name}" type="box" size="{half_len:.5f} {half_t:.5f} {EDGE_STRIP / 2:.5f}" pos="{c}" '
        f'quat="{q}" material="{material}{n}" contype="0" conaffinity="0" density="0" group="1"/>'
    )
    return geom, n


def _cube(tex: str, **faces: str) -> str:
    attrs = " ".join(f'file{k}="tex_{v}.png"' for k, v in faces.items())
    return f'<texture name="{tex}" type="cube" {attrs}/>'


def carton_mjcf(
    asset_dir: Path,
    inner_x: float,
    inner_y: float,
    wall_h: float,
    wall_t: float,
    floor_t: float,
    flap: float,
    name: str = "shipping_carton",
    design: str = DESIGN,
) -> Path:
    if design != DESIGN:
        raise ValueError(f"unknown carton design {design!r}")
    if min(inner_x, inner_y, wall_h, wall_t, floor_t, flap) <= 0:
        raise ValueError("carton dimensions must be positive")
    asset_dir.mkdir(parents=True, exist_ok=True)
    mm = 1000.0
    board = max(BOARD_T, wall_t)
    top = floor_t + wall_h
    ox, oy = inner_x / 2 + wall_t, inner_y / 2 + wall_t  # collision outer half extents
    vy = inner_y / 2 + board / 2  # half width of the end flaps: to the middle of the corner folds
    # elevation of each flap above horizontal: the far one nearly upright, the near one folded out and down
    # until its free edge rests on the station deck; the side ones no longer than rests SIDE_FLAP_REACH out
    down = folded_angle(top, board, flap)
    side = flap
    for _ in range(40):  # shorten the side flaps until they rest within SIDE_FLAP_REACH of the wall
        side_down = folded_angle(top, board, side)
        if side * math.cos(side_down) <= SIDE_FLAP_REACH:
            break
        side -= 0.002

    # Flap faces are drawn as seen from outside with the crease at the bottom; the cube's front face has image
    # up = local +y and right = local +x, so each is turned onto it. Far flap: columns from +y to -y as seen
    # from the robot, the stamp near the free edge at the robot's right; local +x points to its free edge.
    far = _flap_face(80, 2 * vy * mm, flap * mm, printed=True)
    near = _flap_face(77, 2 * vy * mm, flap * mm)  # its local +x points to its crease
    side0 = _flap_face(78, inner_x * mm, side * mm)  # +y flap: local +y points to its free edge
    side1 = _flap_face(79, inner_x * mm, side * mm, printed=True)  # -y flap: local +y to the crease
    files = {
        "kraft": paint.kraft(61, PX),
        "floor": _floor(69, inner_x * mm, inner_y * mm, 2 * ox * mm, 2 * oy * mm),
        "wall_px_in": _wall_inner(63, axis=1, dark_first=True),  # -x face of the +x wall: columns bottom -> top
        "wall_nx_in": _wall_inner(64, axis=1, dark_first=False),  # +x face of the -x wall: columns top -> bottom
        "wall_px_out": _printed_outer(65, top * mm, inner_y * mm, bottom_first=False, panel=False),
        "wall_nx_out": _printed_outer(66, top * mm, inner_y * mm, bottom_first=True, panel=True),
        "wall_y_in": _wall_inner(67, axis=0, dark_first=False),  # image up = +z: dark at the bottom rows
        "wall_y0_out": _side_outer(68, inner_x * mm, top * mm, joint=True),
        "wall_y1_out": _side_outer(70, inner_x * mm, top * mm, joint=False),
        # one tile of the cut edge (rows across the board, columns along the edge), repeated along every edge
        "edge": paint.cut_edge(48, 256, 5, 6),
        "fold": _fold(48, 256, 71),  # one tile of a scored fold, repeated along the wall tops
        "flap_outer": np.rot90(_flap_face(62, 2 * vy * mm, flap * mm, printed=True), k=1),
        "flap_back": paint.kraft(62, PX, 48),
        "flap_far": np.rot90(far, k=-1),
        "flap_near": near.transpose(1, 0, 2),
        "flap_side0": side0,
        "flap_side1": side1[::-1],
    }
    for key, img in files.items():
        # Recycled liner is less orange than the exposed paper at a cut or crease.
        if key not in ("edge", "fold"):
            img = img * (0.93, 0.98, 1.15)
        surfaces.save_map(asset_dir / f"tex_{key}.png", img)
    pm.Solid().add(corner_fold(board, top), uv=pm.tile_uv(KRAFT_TILE)).write(asset_dir / "corner.obj")
    kraft_uv = pm.tile_uv(KRAFT_TILE)
    scores = {  # the scored folds between the walls and their flaps: (elevation, outward, length along the wall)
        "score_x0": (math.radians(FAR_FLAP_DEG), (1.0, 0.0, 0.0), 2 * vy),
        "score_x1": (down, (-1.0, 0.0, 0.0), 2 * vy),
        "score_y0": (side_down, (0.0, 1.0, 0.0), inner_x),
        "score_y1": (side_down, (0.0, -1.0, 0.0), inner_x),
    }
    for key, (e, outward, length) in scores.items():
        o = np.array(outward)
        origin = o * (inner_x / 2 if o[0] else inner_y / 2) + (0.0, 0.0, top)
        shape, place = score_fold(score_outline(e, board), o, origin, length)
        pm.Solid().add(shape, uv=kraft_uv, **place).write(asset_dir / f"{key}.obj")

    hidden = 'group="3" rgba="0.8 0.6 0.4 1"'  # collision walls: not drawn, the boards below are
    visual = 'contype="0" conaffinity="0" density="0" group="1"'
    geoms = [
        f'<geom name="base" type="box" size="{ox:.4f} {oy:.4f} {floor_t / 2:.4f}" pos="0 0 {floor_t / 2:.4f}" material="base"/>'
    ]
    for i, sx in enumerate((1, -1)):  # collision walls at +-x
        geoms.append(
            f'<geom name="wall_x{i}" type="box" size="{wall_t / 2:.4f} {oy:.4f} {wall_h / 2:.4f}" '
            f'pos="{sx * (inner_x / 2 + wall_t / 2):.4f} 0 {floor_t + wall_h / 2:.4f}" {hidden}/>'
        )
    for i, sy in enumerate((1, -1)):  # collision walls at +-y
        geoms.append(
            f'<geom name="wall_y{i}" type="box" size="{inner_x / 2:.4f} {wall_t / 2:.4f} {wall_h / 2:.4f}" '
            f'pos="0 {sy * (inner_y / 2 + wall_t / 2):.4f} {floor_t + wall_h / 2:.4f}" {hidden}/>'
        )
    # drawn walls: the same inner faces, board-thick, from the bench up to the fold strip on their tops; each
    # spans its inner face, and the four corners between them are folds (rounded outside)
    hb = (top - EDGE_STRIP) / 2
    ex, ey, ez = np.eye(3)
    strips: list[tuple[str, int]] = []
    for i, sx in enumerate((1, -1)):
        x = sx * (inner_x / 2 + board / 2)
        geoms.append(
            f'<geom name="board_x{i}" type="box" size="{board / 2:.4f} {inner_y / 2:.4f} {hb:.5f}" '
            f'pos="{x:.4f} 0 {hb:.5f}" material="wall_x{i}" {visual}/>'
        )
        # the fold's image rows run from the inner face to the outer one, where the crease is
        strips.append(
            _edge_strip(f"edge_x{i}", (x, 0, top - EDGE_STRIP), sx * ey, -sx * ex, inner_y / 2, board / 2, "fold")
        )
    for i, sy in enumerate((1, -1)):
        y = sy * (inner_y / 2 + board / 2)
        geoms.append(
            f'<geom name="board_y{i}" type="box" size="{inner_x / 2:.4f} {board / 2:.4f} {hb:.5f}" '
            f'pos="0 {y:.4f} {hb:.5f}" material="wall_y{i}" {visual}/>'
        )
        strips.append(
            _edge_strip(f"edge_y{i}", (0, y, top - EDGE_STRIP), -sy * ex, -sy * ey, inner_x / 2, board / 2, "fold")
        )
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):  # counter-clockwise from +x +y
        yaw = i * math.pi / 2
        geoms.append(
            f'<geom name="corner{i}" type="mesh" mesh="corner" pos="{sx * inner_x / 2:.4f} {sy * inner_y / 2:.4f} 0" '
            f'quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}" material="corner" {visual}/>'
        )
    geoms += [f'<geom name="{key}" type="mesh" mesh="{key}" material="corner" {visual}/>' for key in scores]
    # each flap starts on its scored fold (``flap_root``); its cut edges (the free edge and both ends) carry
    # strips with the board's section
    for i, (sx, e) in enumerate(((1, math.radians(FAR_FLAP_DEG)), (-1, down))):
        out, up = flap_root(e, board)
        c = np.array([sx * (inner_x / 2 + out + flap / 2 * math.cos(e)), 0.0, top + up + flap / 2 * math.sin(e)])
        q = _q_axis("y", -sx * e)
        r = _quat_mat(q)
        geoms.append(
            f'<geom name="flap_x{i}" type="box" size="{flap / 2:.4f} {vy:.4f} {board / 2:.4f}" '
            f'pos="{c[0]:.4f} 0 {c[2]:.4f}" quat="{" ".join(f"{v:.6f}" for v in q)}" material="flap_x{i}" {visual}/>'
        )
        free = sx  # local +x points to the far flap's free edge and to the near flap's crease
        strips.append(
            _edge_strip(f"flap_x{i}_edge", c + r @ (free * ex * flap / 2), r @ ey, r @ (free * ez), vy, board / 2)
        )
        for k, s in enumerate((1, -1)):
            strips.append(
                _edge_strip(f"flap_x{i}_end{k}", c + r @ (s * ey * vy), r @ ex, r @ (s * -ez), flap / 2, board / 2)
            )
    for i, sy in enumerate((1, -1)):
        out, up = flap_root(side_down, board)
        c = np.array(
            [
                0.0,
                sy * (inner_y / 2 + out + side / 2 * math.cos(side_down)),
                top + up + side / 2 * math.sin(side_down),
            ]
        )
        q = _q_axis("x", sy * side_down)
        r = _quat_mat(q)
        geoms.append(
            f'<geom name="flap_y{i}" type="box" size="{inner_x / 2:.4f} {side / 2:.4f} {board / 2:.4f}" '
            f'pos="0 {c[1]:.4f} {c[2]:.4f}" quat="{" ".join(f"{v:.6f}" for v in q)}" material="flap_y{i}" {visual}/>'
        )
        free = sy  # local +y points away from the +y flap's crease and towards the -y flap's
        strips.append(
            _edge_strip(
                f"flap_y{i}_edge", c + r @ (free * ey * side / 2), r @ ex, r @ (free * -ez), inner_x / 2, board / 2
            )
        )
        for k, s in enumerate((1, -1)):
            strips.append(
                _edge_strip(
                    f"flap_y{i}_end{k}", c + r @ (s * ex * inner_x / 2), r @ ey, r @ (s * ez), side / 2, board / 2
                )
            )
    geoms += [g for g, _ in strips]
    textures = [
        _cube("t_base", front="floor", back="kraft", right="kraft", left="kraft", up="kraft", down="kraft"),
        _cube("t_wx0", right="wall_px_out", left="wall_px_in", up="kraft", down="kraft", front="kraft", back="kraft"),
        _cube("t_wx1", right="wall_nx_in", left="wall_nx_out", up="kraft", down="kraft", front="kraft", back="kraft"),
        _cube("t_wy0", up="wall_y0_out", down="wall_y_in", right="kraft", left="kraft", front="kraft", back="kraft"),
        _cube("t_wy1", up="wall_y_in", down="wall_y1_out", right="kraft", left="kraft", front="kraft", back="kraft"),
        *(
            _cube(
                f"t_{tag}",
                front=face,
                back="flap_outer" if tag == "fx0" else "flap_back",
                right="kraft",
                left="kraft",
                up="kraft",
                down="kraft",
            )
            for tag, face in (("fx0", "flap_far"), ("fx1", "flap_near"), ("fy0", "flap_side0"), ("fy1", "flap_side1"))
        ),
        '<texture name="t_edge" type="2d" file="tex_edge.png"/>',
        '<texture name="t_fold" type="2d" file="tex_fold.png"/>',
        '<texture name="t_kraft" type="2d" file="tex_kraft.png"/>',
        '<mesh name="corner" file="corner.obj" inertia="shell"/>',
        *(f'<mesh name="score_{k}" file="score_{k}.obj" inertia="shell"/>' for k in ("x0", "x1", "y0", "y1")),
    ]
    materials = ['<material name="base" texture="t_base" specular="0.08" shininess="0.15"/>'] + [
        f'<material name="{kind}{i}" texture="t_{tex}{i}" specular="0.06" shininess="0.1"/>'
        for kind, tex in (("wall_x", "wx"), ("wall_y", "wy"), ("flap_x", "fx"), ("flap_y", "fy"))
        for i in (0, 1)
    ]
    materials.append('<material name="corner" texture="t_kraft" specular="0.06" shininess="0.1"/>')
    # the cut-edge and fold strips: one tile across the board, whole tiles along the edge (texuniform off)
    for kind in ("edge", "fold"):
        materials += [
            f'<material name="{kind}{n}" texture="t_{kind}" texrepeat="{n} 1" texuniform="false" specular="0.04" '
            f'shininess="0.1"/>'
            for n in sorted({n for g, n in strips if f'material="{kind}{n}"' in g})
        ]
    newline = "\n"
    xml = f"""<mujoco model="{name}">
  <compiler texturedir="." meshdir="."/>
  <default><geom density="400" friction="0.6 0.005 0.0001"/></default>
  <asset>
{newline.join("    " + a for a in textures + materials)}
  </asset>
  <worldbody>
    <body name="carton">
{newline.join("      " + g for g in geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_carton_asset(parameters: dict, directory: Path) -> None:
    carton_mjcf(directory, **parameters).rename(directory / "model.xml")


def carton_asset(
    inner_x: float,
    inner_y: float,
    wall_h: float,
    wall_t: float,
    floor_t: float,
    flap: float,
    *,
    model_dir: str = "fixtures/shipping_carton/v0",
) -> Path:
    parameters = carton_parameters(inner_x, inner_y, wall_h, wall_t, floor_t, flap)
    return resolve_model(model_dir, parameters, lambda d: build_carton_asset(parameters, d))
