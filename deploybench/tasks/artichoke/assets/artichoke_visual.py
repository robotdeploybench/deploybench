"""Artistic (not measured) artichoke appearance: layered bracts, stem and cut end, baked colour.

Visual only. The collision hull, mass and friction come from ``artichoke.make_artichoke``, which
this module does not change. It shares that function's head profile (the same first three random
draws), so the drawn head stays close to the collision hull, and its widest horizontal width is
the sampled caliber.

Geometry: a closed core plus one curved shell per bract, laid out at the golden angle. Each
bract hugs the core at its base and stands proud at its pointed tip; its underside is a second
surface because MuJoCo culls back faces. Colour: MuJoCo has no vertex colours or Blender
shaders, so every part gets one tile of a texture atlas. Deterministic: all randomness comes
from ``ArtichokeShape.seed``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deploybench.tasks.artichoke.assets.artichoke import GOLDEN, ArtichokeShape, _profile, _write_obj, widest_width

ATLAS = 384  # texture side, px
TILES = 8  # tiles per side; tile 0..TILES**2 - 4 are bracts
TILE = ATLAS // TILES
_CORE, _STEM, _CUT = TILES * TILES - 3, TILES * TILES - 2, TILES * TILES - 1
_NT, _NU = 8, 7  # bract grid: along (base -> tip) x across
_AO_PHI, _AO_Z = 180, 120  # cylindrical map of the outermost bract radius, for the baked shade
AO_STRENGTH = 0.68  # darkening of a fully hemmed-in point (judged by eye)


def _noise(rng: np.random.Generator, size: int, cells_y: int, cells_x: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] on a size x size tile (cells set the feature size)."""
    g = rng.uniform(-1.0, 1.0, (cells_y + 1, cells_x + 1))
    y = np.linspace(0, cells_y, size, endpoint=False)
    x = np.linspace(0, cells_x, size, endpoint=False)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = y - iy, x - ix
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None, :]
    a = g[np.ix_(iy, ix)] * (1 - fx) + g[np.ix_(iy, ix + 1)] * fx
    b = g[np.ix_(iy + 1, ix)] * (1 - fx) + g[np.ix_(iy + 1, ix + 1)] * fx
    return a * (1 - fy) + b * fy


def _mix(base: np.ndarray, colour, weight: np.ndarray) -> np.ndarray:
    w = np.clip(weight, 0.0, 1.0)[..., None]
    return base * (1 - w) + np.asarray(colour) * w


def _smooth(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _bract_tile(rng, green, purple, level: float, wear: float, vrng) -> np.ndarray:
    """Colour of one bract: row = base (0) -> tip (1), column = across the bract."""
    t = np.linspace(0, 1, TILE)[:, None] * np.ones((1, TILE))
    u = np.ones((TILE, 1)) * np.linspace(-1, 1, TILE)[None, :]
    c = np.ones((TILE, TILE, 3)) * green * rng.uniform(0.84, 1.16)
    c = _mix(c, np.minimum(green * 1.55 + 0.03, 0.82), 0.7 * (1 - _smooth(0.05, 0.55, t)))  # pale fleshy base
    # A broad fleshy rib branches into fibres that fan out towards the shoulders.
    grain = _noise(rng, TILE, 5, 22)
    bloom = _noise(rng, TILE, 7, 7)
    c *= (1 + 0.13 * grain + 0.11 * bloom)[..., None]
    rib = u + 0.06 * _noise(vrng, TILE, 4, 3)
    veins = np.sin(np.pi * (rib * (5.0 - 2.0 * t) + 0.28 * bloom))
    c *= (1 + 0.15 * np.exp(-((veins / 0.32) ** 2)) + 0.26 * np.exp(-((rib / 0.21) ** 2)))[..., None]

    # Olive outer leaves, plum on the crown, with narrow straw-coloured margins.
    blush = purple * _smooth(0.49, 0.94, t + 0.20 * _noise(rng, TILE, 4, 4)) * (0.42 + 0.58 * level)
    c = _mix(c, (0.36, 0.15, 0.24), blush)
    c *= (1 - 0.32 * _smooth(0.52, 0.92, np.abs(u)))[..., None]
    edge = np.maximum(np.abs(u), t)
    rim = _smooth(0.89, 0.99, edge + 0.025 * grain)
    c = _mix(c, (0.81, 0.79, 0.43), 0.68 * rim)
    dry = _smooth(0.87, 0.99, t + 0.05 * bloom - 0.13 * np.abs(u))
    c = _mix(c, (0.51, 0.33, 0.13), dry)
    for _ in range(rng.poisson(0.8 * wear)):  # bruises and scuffs
        du, dt = u - rng.uniform(-0.8, 0.8), t - rng.uniform(0.35, 0.95)
        r = np.sqrt((du / rng.uniform(0.12, 0.45)) ** 2 + (dt / rng.uniform(0.05, 0.18)) ** 2)
        spot = (1 - _smooth(0.4, 1.3, r + 0.5 * _noise(rng, TILE, 9, 9))) * rng.uniform(0.45, 0.85)
        c = _mix(c, (0.29, 0.19, 0.09), spot)
    c *= (0.86 + 0.14 * _smooth(0.0, 0.42, t))[..., None]  # soft darkening toward the base; see _bract_shade
    return c


def _resample(grid: np.ndarray, n_t: int, n_u: int) -> np.ndarray:
    """Bilinear resampling of a (rows, cols, channels) surface grid."""
    rows, cols = grid.shape[:2]
    t, u = np.linspace(0, rows - 1, n_t), np.linspace(0, cols - 1, n_u)
    i, j = np.minimum(t.astype(int), rows - 2), np.minimum(u.astype(int), cols - 2)
    ft, fu = (t - i)[:, None, None], (u - j)[None, :, None]
    top = grid[np.ix_(i, j)] * (1 - fu) + grid[np.ix_(i, j + 1)] * fu
    bottom = grid[np.ix_(i + 1, j)] * (1 - fu) + grid[np.ix_(i + 1, j + 1)] * fu
    return top * (1 - ft) + bottom * ft


def _bract_shade(surfaces: list[np.ndarray], z_lo: float, z_hi: float, base) -> list[np.ndarray]:
    """Ambient shade per bract tile: how much the neighbouring bracts stand above each texel.

    The outer faces form a height field over ``(angle, z)``: their radius above ``base(z)``, the
    head's smooth profile, so that the roundness of the head itself casts no shade. From every
    texel it is sampled a few millimetres away in twelve directions; the steepest rise per
    direction, averaged, is the share of the sky that is hidden. ``surfaces`` are (rows, cols, 3)
    grids of (radius, angle, z). Returns a brightness factor per texel (1 = open).
    """
    height = np.full((_AO_Z, _AO_PHI), -1.0)  # -1: no bract in this cell

    def cells(angle: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row = np.clip(((z - z_lo) / (z_hi - z_lo) * _AO_Z).astype(int), 0, _AO_Z - 1)
        return row, (angle / (2 * math.pi) * _AO_PHI).astype(int) % _AO_PHI

    for surface in surfaces:
        r, angle, z = np.moveaxis(_resample(surface, 64, 64), -1, 0)
        np.maximum.at(height, cells(angle, z), r - base(z))

    factors, seen = [], []
    for surface in surfaces:
        r, angle, z = np.moveaxis(_resample(surface, TILE, TILE), -1, 0)
        # Each ray starts at the same texel. Only its neighbour changes with direction and distance.
        relief = r - base(z)
        radius = np.maximum(r, 0.004)
        hidden = np.zeros_like(r)
        for direction in np.linspace(0.0, 2 * math.pi, 12, endpoint=False):
            steepest = np.zeros_like(r)
            for distance in (0.0009, 0.0019, 0.0034):  # m
                a = angle + distance * math.cos(direction) / radius
                zz = z + distance * math.sin(direction)
                above = height[cells(a, zz)] - relief - 0.00015
                steepest = np.maximum(steepest, np.clip(above / (0.45 * distance), 0.0, 1.0))
            hidden += steepest / 12
        # a 3 x 3 blur keeps the map's cells from showing as speckle
        pad = np.pad(hidden, 1, mode="edge")
        hidden = sum(pad[a : a + TILE, b : b + TILE] for a in range(3) for b in range(3)) / 9
        factors.append(1.0 - AO_STRENGTH * _smooth(0.08, 0.75, hidden))
        # a texel can be seen if no other bract covers it (most of a bract's base lies under the next)
        seen.append(height[cells(angle, z)] - relief < 0.0004)
    # keep the head's overall brightness, judged on what can be seen
    typical = float(np.median(np.stack(factors)[np.stack(seen)]))
    return [np.minimum(f / typical, 1.10) for f in factors]


def make_visual(shape: ArtichokeShape) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(vertices, triangles, texture coordinates, uint8 RGB atlas) in the stem-cut frame."""
    shared = np.random.default_rng(shape.seed)  # the collision generator's stream: same profile
    base_frac = shared.uniform(0.22, 0.32)
    widest = shared.uniform(0.36, 0.46)
    top_frac = shared.uniform(0.10, 0.18)
    rng = np.random.default_rng([shape.seed, 1])
    vrng = np.random.default_rng([shape.seed, 2])  # veins only: keeps the main stream, hence the geometry, unchanged

    H, z0, D = shape.height, shape.stem_len, shape.diameter
    # Three looks as seen in the heap (judged by eye; shares are assumed): fresh, dull olive, browned
    kind = rng.choice(3, p=(0.58, 0.24, 0.18))
    green = np.array([(0.43, 0.59, 0.26), (0.45, 0.51, 0.23), (0.38, 0.37, 0.20)][kind])
    green = green * rng.uniform(0.9, 1.1) + rng.uniform(-1, 1) * np.array([0.03, 0.015, -0.01])
    purple = rng.beta(1.2, 3.5) if kind < 2 else rng.uniform(0.4, 0.9)
    wear = rng.uniform(*[(0.1, 0.8), (0.6, 1.5), (1.2, 2.4)][kind])
    looseness = rng.uniform(0.55, 1.25)  # how far the bract tips stand off

    verts: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    atlas = np.zeros((ATLAS, ATLAS, 3))
    count = 0

    def tile_uv(tile: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a (across) and b (along) in [0, 1] -> atlas coordinates, one texel inside the tile."""
        row, col = divmod(tile, TILES)
        pad = 1.0
        return np.stack(
            [(col * TILE + pad + a * (TILE - 2 * pad)) / ATLAS, (row * TILE + pad + b * (TILE - 2 * pad)) / ATLAS], -1
        )

    def paint(tile: int, img: np.ndarray) -> None:
        row, col = divmod(tile, TILES)
        atlas[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE] = img

    def grid(xyz: np.ndarray, uv: np.ndarray, flip: bool = False) -> None:
        """Add a (rows, cols) vertex grid; the default winding faces d/dcol x d/drow."""
        nonlocal count
        n_r, n_c = xyz.shape[:2]
        i = np.arange(n_r * n_c).reshape(n_r, n_c) + count
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        faces.append(f[:, ::-1] if flip else f)
        verts.append(xyz.reshape(-1, 3))
        uvs.append(uv.reshape(-1, 2))
        count += n_r * n_c

    def cyl(r, phi, z) -> np.ndarray:
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)

    def radius(s: np.ndarray) -> np.ndarray:
        return 0.5 * D * _profile(s, base_frac, widest, top_frac)

    # ---- core: closes the head behind the bracts (seen only in the gaps between them)
    s = np.linspace(0.0, 1.0, 14)
    phi = np.linspace(0.0, 2 * math.pi, 29)
    S, PHI = np.meshgrid(s, phi, indexing="ij")
    core_r = (0.85 - 0.42 * _smooth(0.70, 0.98, S)) * radius(S)
    core_r[-1] = 0.0
    a = PHI / (2 * math.pi)
    grid(cyl(core_r, PHI, z0 + 0.98 * H * S), tile_uv(_CORE, a, S))
    core = np.ones((TILE, TILE, 3)) * green * 0.72
    core = _mix(core, (0.55, 0.60, 0.32), 0.6 * (1 - _smooth(0.0, 0.3, np.linspace(0, 1, TILE)))[:, None])
    bud = _smooth(0.75, 0.95, np.linspace(0, 1, TILE))[:, None] * np.ones((1, TILE))
    core = _mix(core, green * 0.9 + purple * np.array([0.02, -0.08, 0.02]), bud)
    paint(_CORE, core * (1 + 0.12 * _noise(rng, TILE, 8, 8))[..., None])

    # ---- bracts, spiralling from the base to the tip; the last ones close the crown
    n_b = min(shape.n_bracts, _CORE)
    phase = rng.uniform(0, 2 * math.pi)
    outer: list[np.ndarray] = []  # (radius, angle, z) of every bract's outer face
    t = np.linspace(0.0, 1.0, _NT)
    u = np.linspace(-1.0, 1.0, _NU)
    T, U = np.meshgrid(t, u, indexing="ij")
    for k in range(n_b):
        q = k / (n_b - 1)
        s_lo = 0.015 + 0.71 * q**0.95 + rng.uniform(-0.012, 0.012)
        s_hi = min(s_lo + (0.33 - 0.02 * q) * rng.uniform(0.9, 1.12), 1.0)
        phi_k = phase + k * GOLDEN + rng.uniform(-0.07, 0.07)
        half = (0.65 - 0.06 * q) * rng.uniform(0.92, 1.1)
        # Keep the final row spread across the curved tip. Collapsing every point
        # onto its centreline pinches the texture and folds the shell back on itself.
        w = half * (0.65 + 0.35 * np.sin(math.pi * T) - 0.28 * T**3)
        sv = s_lo + (s_hi - s_lo) * T * (1.0 - 0.19 * U**2 * T)
        flare = (0.055 + 0.028 * (1 - q)) * looseness * rng.uniform(0.65, 1.25)
        lift = flare * (1 - 0.85 * _smooth(0.62, 0.95, np.array(q))) * _smooth(0.42, 1.0, T) * (1 - 0.35 * U**2)
        # Cupped shoulders and a raised midrib, with a slight twist between layers.
        keel = (0.07 * (1 - U**2) + 0.025 * np.exp(-((U / 0.28) ** 2))) * np.sin(math.pi * T * 0.9)
        r = radius(np.minimum(sv, 0.985)) * (0.89 + keel + lift + 0.021 * U)
        if q > 0.74:  # crown bracts converge into the closed tip
            r *= 1.0 - 0.94 * (q - 0.74) / 0.26 * _smooth(0.61, 1.0, T)
        ang = phi_k + U * w + rng.uniform(-0.085, 0.085) * T**2
        zz = z0 + H * np.clip(sv, 0.0, 1.0)
        uv = tile_uv(k, (U + 1) / 2, T)
        grid(cyl(r, ang, zz), uv)  # outer face
        outer.append(np.stack([r, ang, zz], -1))
        thick = D * 0.020 * (1 - 0.65 * T) * (1 - 0.8 * U**2) + D * 0.0015
        grid(cyl(np.maximum(r - thick, 0.0), ang, zz), uv, flip=True)  # underside
        paint(k, _bract_tile(rng, green, purple * rng.uniform(0.5, 1.2), q, wear * rng.uniform(0.3, 1.7), vrng))

    def profile(z: np.ndarray) -> np.ndarray:
        return 0.89 * radius(np.clip((z - z0) / H, 0.0, 0.985))

    for k, factor in enumerate(_bract_shade(outer, z0, z0 + 1.02 * H, profile)):
        row, col = divmod(k, TILES)
        atlas[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE] *= factor[..., None]

    # ---- ribbed stem, slightly irregular, with a browned cut face
    rs = shape.stem_diam / 2.0
    n_a, ribs = 24, int(rng.integers(7, 11))
    h = np.linspace(0.0, 1.0, 7)
    ang = np.linspace(0.0, 2 * math.pi, n_a + 1)
    HH, AA = np.meshgrid(h, ang, indexing="ij")
    rr = rs * (0.98 + 0.07 * np.cos(ribs * AA) + 0.43 * _smooth(0.6, 1.0, HH) - 0.03 * (HH < 0.01))
    stem_xyz = cyl(rr, AA, HH * (z0 + 0.04 * H))
    grid(stem_xyz, tile_uv(_STEM, AA / (2 * math.pi), HH))
    yy = np.linspace(0, 1, TILE)[:, None] * np.ones((1, TILE))
    stem = np.ones((TILE, TILE, 3)) * (green * 1.12 + np.array([0.05, 0.05, 0.02]))
    stem *= (1 + 0.18 * np.cos(ribs * np.linspace(0, 2 * math.pi, TILE)))[None, :, None]
    stem *= (0.87 * (1 + 0.17 * _noise(rng, TILE, 3, 31)))[..., None]
    stem = _mix(stem, (0.36, 0.24, 0.12), (1 - _smooth(0.03, 0.20, yy + 0.07 * _noise(rng, TILE, 6, 8))))
    stem = _mix(stem, (0.82, 0.79, 0.50), 0.55 * _smooth(0.52, 1, yy))
    paint(_STEM, stem)
    # cut face: polar grid, centre outwards, facing -z
    rim_xy = stem_xyz[0]
    rings = np.linspace(0.0, 1.0, 4)[:, None, None]
    cap = rim_xy[None] * rings
    cap[..., 2] = 0.0
    cap_uv = tile_uv(_CUT, 0.5 + 0.5 * rings[..., 0] * np.cos(ang), 0.5 + 0.5 * rings[..., 0] * np.sin(ang))
    grid(cap, cap_uv)
    gy, gx = np.mgrid[-1 : 1 : TILE * 1j, -1 : 1 : TILE * 1j]
    rho = np.hypot(gx, gy) + 0.06 * _noise(rng, TILE, 7, 7)
    cut = np.ones((TILE, TILE, 3)) * (0.66, 0.60, 0.36)
    cut = _mix(cut, (0.50, 0.37, 0.19), _smooth(0.0, 0.8, _noise(rng, TILE, 5, 5) + 0.4 * wear))  # oxidised pith
    cut = _mix(cut, (0.34, 0.22, 0.10), 1 - _smooth(0.03, 0.10, np.abs(rho - 0.58)))  # vascular ring
    cut = _mix(cut, (0.30, 0.31, 0.14), _smooth(0.78, 0.92, rho))  # skin
    bundles = np.cos(2 * ribs * np.arctan2(gy, gx))
    cut = _mix(cut, (0.32, 0.18, 0.07), _smooth(0.5, 1, bundles) * np.exp(-(((rho - 0.69) / 0.12) ** 2)))
    paint(_CUT, cut * (1 + 0.18 * _noise(vrng, TILE, 21, 21))[..., None])

    v = np.vstack(verts)
    f = np.vstack(faces)
    uv_all = np.vstack(uvs)

    # axial extent as before (tip at stem_len + 1.01 height), then the widest width = the caliber
    head = v[:, 2] > z0 + 0.04 * H
    top = v[head, 2].max()
    zc = z0 + 0.04 * H
    v[head, 2] = zc + (v[head, 2] - zc) * (z0 + 1.01 * H - zc) / (top - zc)
    w_now, _ = widest_width(v)
    v[:, :2] *= D / w_now
    img = (np.clip(atlas, 0.0, 1.0) * 255).astype(np.uint8)
    return v, f, uv_all, img


def write_visual(shape: ArtichokeShape, directory: Path) -> None:
    """Overwrite ``visual.obj`` and ``texture.png`` of an exported head; nothing else is touched."""
    from PIL import Image

    v, f, uv, img = make_visual(shape)
    _write_obj(directory / "visual.obj", v, f, uv)
    Image.fromarray(img).save(directory / "texture.png", optimize=True)
