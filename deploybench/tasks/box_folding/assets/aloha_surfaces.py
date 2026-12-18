"""Artistic (not measured) textures for the ALOHA-style box-folding workcell.

Visual only. Every image is drawn by NumPy code from a fixed seed: nothing is sampled from the
reference footage, only the general look was used as a guide (pale maple butcher block with narrow
planks and end joints, kraft corrugated cardboard, worn black anodised aluminium, a workshop
concrete floor).  The helpers of :mod:`deploybench.tasks.common.assets.fixtures.surfaces` do the noise work.

All maps are float RGB arrays in [0, 1] (rows along +y, columns along +x for the planar ones).
``write_aloha_textures`` saves them as PNG files and returns their paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from deploybench.tasks.common.assets.fixtures.surfaces import mix, noise, save_map, scratches, smooth

MAPLE = np.array([0.90, 0.73, 0.43])


def _paint_knot(img: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> None:
    # Both blends vanish beyond 2.2 radii. Clip to the board before computing the rings.
    x0, x1 = max(0, int(cx - 2.2 * rx)), min(img.shape[1], int(cx + 2.2 * rx) + 1)
    y0, y1 = max(0, int(cy - 2.2 * ry)), min(img.shape[0], int(cy + 2.2 * ry) + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    rings = 0.5 + 0.5 * np.cos(d * 9.0)
    patch = mix(img[y0:y1, x0:x1], (0.38, 0.22, 0.10), 0.85 * smooth(1.0, 0.2, d) * (0.5 + 0.5 * rings))
    img[y0:y1, x0:x1] = mix(patch, (0.60, 0.40, 0.20), 0.25 * smooth(2.2, 1.0, d))


def maple_butcher_block(
    seed: int = 21,
    width_px: int = 1024,
    height_px: int = 1024,
    size_m: tuple[float, float] = (1.8, 1.2),
    strip_m: float = 0.042,
) -> np.ndarray:
    """Maple butcher block: narrow strips along +x, random-length pieces joined end to end, pale
    and orange pieces side by side, fine grain, small knots, a few dark splits and a soft sheen.

    ``size_m`` is the (x, y) extent the map covers; the strip width is in metres, so the seams
    keep their spacing when the map is stretched over a larger bench.
    """
    rng = np.random.default_rng(seed)
    shape = (height_px, width_px)
    px_m_y, px_m_x = height_px / size_m[1], width_px / size_m[0]
    img = np.ones((*shape, 3)) * MAPLE
    seam = np.zeros(shape)
    tone = np.zeros(shape)
    warm = np.zeros(shape)

    y = 0.0  # strips of slightly varying width, each cut into random-length pieces
    while y < height_px:
        h = strip_m * px_m_y * rng.uniform(0.8, 1.25)
        y0, y1 = int(y), min(int(y + h), height_px)
        y += h
        if y1 <= y0:
            continue
        seam[y0 : min(y0 + 2, y1)] = 1.0
        x = -rng.uniform(0, 0.8) * px_m_x
        while x < width_px:
            length = rng.uniform(0.25, 0.9) * px_m_x
            x0, x1 = max(int(x), 0), min(int(x + length), width_px)
            x += length
            if x1 <= x0:
                continue
            tone[y0:y1, x0:x1] = rng.normal(0.0, 0.07)
            warm[y0:y1, x0:x1] = rng.normal(0.0, 1.0)
            seam[y0:y1, x0 : x0 + 1] = 0.8  # end joint
    img *= (1 + tone + 0.045 * noise(rng, shape, (3, 4)) + 0.04 * noise(rng, shape, (9, 12)))[..., None]
    img = mix(img, (0.80, 0.50, 0.26), smooth(0.4, 2.2, warm) * 0.22)
    img = mix(img, (0.93, 0.80, 0.55), smooth(0.4, 2.2, -warm) * 0.28)

    # grain: long fine streaks (few cells along x, many across) and a faint wobbling fine line set
    streak = 0.6 * noise(rng, shape, (height_px // 2, 3)) + 0.4 * noise(rng, shape, (height_px // 5, 6))
    rows = np.arange(height_px)[:, None] / (px_m_y * 0.0035)
    fine = np.sin(2 * np.pi * rows + 3.5 * noise(rng, shape, (6, 3)))
    img *= (1 + 0.05 * streak + 0.010 * fine * (0.4 + 0.6 * smooth(-0.3, 0.6, streak)))[..., None]
    pores = smooth(0.62, 0.9, noise(rng, shape, (height_px, 2)) + 0.3 * noise(rng, shape, (80, 40)))
    img = mix(img, (0.62, 0.40, 0.20), 0.16 * pores)

    area = size_m[0] * size_m[1] / 2.2
    for _ in range(max(2, int(6 * area))):  # knots with growth rings
        cx, cy = rng.uniform(0, width_px), rng.uniform(0, height_px)
        rx, ry = rng.uniform(0.006, 0.014) * px_m_x, rng.uniform(0.004, 0.009) * px_m_y
        _paint_knot(img, cx, cy, rx, ry)
    for _ in range(max(2, int(5 * area))):  # dark splits along the grain
        cx, cy = rng.uniform(0, width_px), rng.uniform(0, height_px)
        n = int(rng.uniform(0.05, 0.22) * px_m_x)
        xs = (cx + np.arange(n)).astype(int) % width_px
        ys = (cy + np.cumsum(rng.normal(0, 0.25, n))).astype(int) % height_px
        img[ys, xs] *= (1 - 0.55 * smooth(0.0, 0.2, np.sin(np.linspace(0, np.pi, n))))[:, None]

    seam = np.clip(seam * (0.6 + 0.4 * (0.5 + 0.5 * noise(rng, shape, (height_px // 8, 12)))), 0, 1)
    img *= (1 - 0.30 * seam)[..., None]
    img = mix(img, (0.97, 0.86, 0.62), 0.22 * np.roll(seam, 2, axis=0) * (1 - seam))  # lacquer catches the edge
    img *= (1 + 0.012 * noise(rng, shape, (height_px // 2, width_px // 2)))[..., None]
    sheen = smooth(0.35, 1.0, noise(rng, shape, (3, 4)) + 0.4 * noise(rng, shape, (7, 9)))
    img = mix(img, (1.0, 0.92, 0.74), 0.10 * sheen)  # soft lacquer glare
    return np.clip(img, 0.0, 1.0)


def maple_bench_top(length: float, width: float, px_per_m: int = 600, seed: int = 21) -> np.ndarray:
    """The maple map for a bench top of ``length`` (x) by ``width`` (y) metres, in the repo's bench
    convention: image rows along +x (down the image), columns along +y, strips running along x."""
    rows, cols = int(length * px_per_m), int(width * px_per_m)
    return maple_butcher_block(seed, width_px=rows, height_px=cols, size_m=(length, width)).transpose(1, 0, 2)


def kraft_cardboard(seed: int = 31, size: int = 512, variant: str = "outer") -> np.ndarray:
    """Plain kraft board: fibre mottling, faint corrugation lines and flecks; no printing.

    ``variant`` is "outer" (warm brown liner) or "inner" (paler, greyer liner of the box inside).
    """
    rng = np.random.default_rng(seed)
    s = (size, size)
    base = {"outer": (0.72, 0.56, 0.36), "inner": (0.70, 0.65, 0.57)}[variant]
    img = np.ones((size, size, 3)) * base
    mott = 0.7 * noise(rng, s, (6, 6)) + 0.3 * noise(rng, s, (22, 22))
    fibre = noise(rng, s, (size // 2, size // 18))  # short horizontal fibres
    img *= (1 + 0.05 * mott + 0.035 * fibre + 0.02 * noise(rng, s, (size, size)))[..., None]
    flute = np.sin(2 * np.pi * np.arange(size)[None, :] / (size / 24.0))  # corrugation shows through
    img *= (1 + 0.018 * flute * (0.6 + 0.4 * mott))[..., None]
    img = mix(img, (0.38, 0.27, 0.16), 0.35 * smooth(0.82, 0.95, noise(rng, s, (size // 2, size // 2))))
    pale = smooth(0.75, 1.0, noise(rng, s, (size // 4, size // 4)) * fibre)
    return np.clip(mix(img, (0.82, 0.70, 0.50), 0.25 * pale), 0.0, 1.0)


def kraft_edge(seed: int = 32, size: int = 128) -> np.ndarray:
    """Cut edge of corrugated board: the flute zig-zag as dark and pale stripes between liners."""
    rng = np.random.default_rng(seed)
    flute = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(size)[None, :] / size * 8)
    img = np.ones((size, size, 3)) * np.array([0.58, 0.42, 0.24])
    img *= (0.80 + 0.30 * flute + 0.05 * noise(rng, (size, size), (4, 16)))[..., None]
    img[: size // 8] = (0.66, 0.50, 0.32)
    img[-size // 8 :] = (0.66, 0.50, 0.32)
    return np.clip(img, 0.0, 1.0)


def worn_black_anodised(seed: int = 41, size: int = 512, wear: float = 1.0) -> np.ndarray:
    """Black anodised aluminium: near-black satin with fine brushing, grey scuffs where the
    anodising has rubbed off, pale scratches and a faint dust bloom."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    brush = noise(rng, s, (size // 3, 3))
    img = np.ones((size, size, 3)) * np.array([0.055, 0.057, 0.062])
    img *= (1 + 0.20 * brush + 0.10 * noise(rng, s, (4, 4)))[..., None]
    scuff = smooth(0.35, 0.95, noise(rng, s, (7, 7)) + 0.6 * noise(rng, s, (30, 30)) * noise(rng, s, (3, 3)))
    img = mix(img, (0.30, 0.31, 0.33), wear * 0.55 * scuff * smooth(0.0, 1.0, brush + 0.8))
    img = mix(img, (0.17, 0.17, 0.17), 0.18 * smooth(0.4, 1.0, noise(rng, s, (10, 10))))
    return np.clip(scratches(rng, img, int(size * 0.5 * wear), 0.12), 0.0, 1.0)


def painted_steel(seed: int = 61, size: int = 256) -> np.ndarray:
    """Grey powder-coated shelving steel: soft mottling, vertical rolled-sheet streaks, chips."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array([0.40, 0.42, 0.42])
    img *= (1 + 0.06 * noise(rng, s, (3, 3)) + 0.04 * noise(rng, s, (size // 3, 4)))[..., None]
    img = mix(img, (0.62, 0.62, 0.60), 0.30 * smooth(0.6, 1.0, noise(rng, s, (size // 4, size // 4))))  # chips
    img = mix(img, (0.26, 0.25, 0.22), 0.25 * smooth(0.2, 1.0, noise(rng, s, (5, 5))))  # dust
    return np.clip(img, 0.0, 1.0)


def workshop_concrete(seed: int = 51, size: int = 512, size_m: float = 2.0) -> np.ndarray:
    """Sealed workshop concrete: warm grey trowel mottling, pits, hairline cracks, oil stains and
    saw-cut joints every metre (``size_m`` is the width the tile covers)."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array([0.49, 0.46, 0.41])
    mottle = 0.5 * noise(rng, s, (4, 4)) + 0.3 * noise(rng, s, (14, 14)) + 0.2 * noise(rng, s, (60, 60))
    img *= (1 + 0.10 * mottle + 0.03 * noise(rng, s, (size // 2, size // 2)))[..., None]
    img = mix(img, (0.22, 0.22, 0.21), 0.5 * smooth(0.78, 0.92, noise(rng, s, (size // 2, size // 2))))
    oil = smooth(0.35, 0.9, noise(rng, s, (5, 5)) + 0.4 * noise(rng, s, (18, 18)))
    img = mix(img, (0.20, 0.19, 0.18), 0.32 * oil * smooth(0.2, 0.8, noise(rng, s, (2, 2)) + 0.5))
    for _ in range(5):  # hairline cracks as random walks
        n = int(rng.uniform(0.2, 0.7) * size)
        x0, y0 = rng.uniform(0, size, 2)
        steps = np.cumsum(rng.normal(0, 0.9, (n, 2)) + rng.normal(0, 1, 2) * 0.8, axis=0)
        img[((y0 + steps[:, 1]) % size).astype(int), ((x0 + steps[:, 0]) % size).astype(int)] *= 0.55
    joint, period = max(1, size // 256), max(int(size / max(size_m, 1e-6)), 8)
    for k in range(0, size, period):
        img[:, k : k + joint] *= 0.6
        img[k : k + joint, :] *= 0.6
    return np.clip(img, 0.0, 1.0)


def write_aloha_textures(directory: Path) -> dict[str, Path]:
    """Write every texture of the workcell into ``directory`` and return name -> path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    images = {
        "maple": maple_butcher_block(),
        "kraft_outer": kraft_cardboard(31, 512, "outer"),
        "kraft_inner": kraft_cardboard(33, 512, "inner"),
        "kraft_edge": kraft_edge(),
        "black_anodised": worn_black_anodised(),
        "concrete": workshop_concrete(),
        "painted_steel": painted_steel(),
    }
    return {name: save_map(directory / f"aloha_{name}.png", img) for name, img in images.items()}
