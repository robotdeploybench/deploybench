"""Artistic (not measured) textures of the screw-sorting station: worn bench top, kraft box, dark bin
plastic, printed labels, compartment floors, workshop floor.

Visual only, like ``surfaces``: every image is drawn by code from a fixed seed; nothing is sampled
or cropped from the source footage. The look (colour families, wear, the layout of the labels) was
judged by eye against the dataset's head-camera frames, which stay outside the repository. The labels
show nominal sizes, pictograms and simulated print, with no brand or copied inventory data.

Images are float RGB arrays in [0, 1], row 0 at the top. Feature sizes are given in pixels at the
resolution each fixture asks for (stated in the docstrings).
"""

from __future__ import annotations

import math

import numpy as np

from deploybench.tasks.common.assets.fixtures.surfaces import mix, noise, scratches, smooth


def _blur(a: np.ndarray, k: int = 1) -> np.ndarray:
    """Box blur of radius ``k`` px (separable, edges clamped): softens strokes drawn at one pixel."""
    out = a
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (k, k)
        p = np.pad(out, pad, mode="edge")
        c = np.cumsum(p, axis=axis, dtype=float)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        n = out.shape[axis]
        out = (np.take(c, np.arange(2 * k + 1, n + 2 * k + 1), axis=axis) - np.take(c, np.arange(n), axis=axis)) / (
            2 * k + 1
        )
    return out


def _strokes(rng: np.random.Generator, shape: tuple[int, int], n: int, length: tuple[float, float], segments: int = 1):
    """Mask of ``n`` thin random strokes (polylines of ``segments`` pieces), each with its own strength."""
    from PIL import Image, ImageDraw

    rows, cols = shape
    mask = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(n):
        x, y = rng.uniform(0, cols), rng.uniform(0, rows)
        heading = rng.uniform(0, 2 * math.pi)
        points = [(x, y)]
        for _ in range(segments):
            heading += rng.normal(0.0, 0.5 if segments > 1 else 0.0)
            step = rng.uniform(*length) / segments
            x, y = x + step * math.cos(heading), y + step * math.sin(heading)
            points.append((x, y))
        draw.line(points, fill=int(rng.uniform(90, 255)), width=1)
    return np.asarray(mask, dtype=float) / 255.0


def _dots(rng: np.random.Generator, shape: tuple[int, int], n: int, radius: tuple[float, float]) -> np.ndarray:
    """Mask of ``n`` small round specks."""
    from PIL import Image, ImageDraw

    rows, cols = shape
    mask = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(n):
        x, y, r = rng.uniform(0, cols), rng.uniform(0, rows), rng.uniform(*radius)
        rx, ry = r * rng.uniform(0.7, 1.3), r * rng.uniform(0.7, 1.3)
        draw.ellipse([x - rx, y - ry, x + rx, y + ry], fill=int(rng.uniform(120, 255)))
    return np.asarray(mask, dtype=float) / 255.0


def bench_top(seed: int, rows: int = 800, cols: int = 1300) -> np.ndarray:
    """Worn plywood bench top, drawn once over the whole top (no repeat), about 1 px per mm.

    A pale tan board with drifting tone, paler scuffed areas, darker oil-soaked patches, dark stains (some
    with a dried rim), cup and glue rings, knife scratches, pencil and marker lines, specks of dirt and
    a few ink dots. No grain figure or knots: a sanded, used workshop board. Matt."""
    rng = np.random.default_rng(seed)
    s = (rows, cols)
    img = np.ones(s + (3,)) * np.array((0.74, 0.60, 0.43))
    tone = 0.05 * noise(rng, s, (3, 5)) + 0.035 * noise(rng, s, (9, 14)) + 0.018 * noise(rng, s, (40, 64))
    fibre = 0.012 * noise(rng, s, (rows // 3, 12)) + 0.03 * noise(rng, s, (rows // 3, cols // 3))  # sanded fibres
    img *= (1 + tone + fibre)[..., None]
    img = mix(img, (0.60, 0.45, 0.30), 0.45 * smooth(0.1, 0.9, noise(rng, s, (4, 6)) + 0.4 * noise(rng, s, (13, 21))))
    scuff = smooth(0.2, 0.8, noise(rng, s, (5, 8)) + 0.5 * noise(rng, s, (22, 34)))
    img = mix(img, (0.76, 0.67, 0.55), 0.3 * scuff * (0.7 + 0.3 * noise(rng, s, (60, 90))))
    yy, xx = np.mgrid[0:rows, 0:cols].astype(float)
    warp = (
        noise(rng, s, (7, 11)) + 0.6 * noise(rng, s, (24, 40)),
        noise(rng, s, (7, 11)) + 0.6 * noise(rng, s, (24, 40)),
    )
    # stains: irregular soaked patches, a few large and pale, more small and darker; some with a dried rim
    for i in range(32):
        r = rng.uniform(30, 100) if i < 9 else rng.uniform(10, 32)
        cy, cx = rng.uniform(0, rows), rng.uniform(0, cols)
        y0, y1, x0, x1 = (max(int(cy - 2.2 * r), 0), min(int(cy + 2.2 * r) + 1, rows),
                          max(int(cx - 2.2 * r), 0), min(int(cx + 2.2 * r) + 1, cols))  # fmt: skip
        if y1 <= y0 or x1 <= x0:
            continue
        w = (slice(y0, y1), slice(x0, x1))
        stretch = rng.uniform(0.55, 1.0)
        d = np.hypot((yy[w] - cy) / (r * stretch) + 0.9 * warp[0][w], (xx[w] - cx) / r + 0.9 * warp[1][w])
        colour = (0.40, 0.27, 0.16) if rng.random() < 0.75 else (0.38, 0.31, 0.25)
        strength = rng.uniform(0.15, 0.32) if i < 9 else rng.uniform(0.3, 0.6)
        weight = strength * smooth(1.0, 0.3, d) * (0.75 + 0.25 * noise(rng, (y1 - y0, x1 - x0), (4, 4)))
        if rng.random() < 0.15:
            weight = weight + rng.uniform(0.08, 0.2) * np.exp(-(((d - 0.92) / 0.10) ** 2))
        img[w] = mix(img[w], colour, weight)
    # cup, tin and glue rings: thin, often broken circles
    for _ in range(7):
        r, width = rng.uniform(14, 42), rng.uniform(0.7, 1.4)
        cy, cx = rng.uniform(0, rows), rng.uniform(0, cols)
        y0, y1, x0, x1 = (max(int(cy - r - 6), 0), min(int(cy + r + 7), rows),
                          max(int(cx - r - 6), 0), min(int(cx + r + 7), cols))  # fmt: skip
        if y1 <= y0 or x1 <= x0:
            continue
        w = (slice(y0, y1), slice(x0, x1))
        d = np.hypot(yy[w] - cy, xx[w] - cx)
        arc = smooth(
            -0.3, 0.5, np.cos(np.arctan2(yy[w] - cy, xx[w] - cx) - rng.uniform(0, 2 * math.pi)) + rng.uniform(0, 0.8)
        )
        img[w] = mix(img[w], (0.52, 0.40, 0.29), rng.uniform(0.15, 0.35) * arc * np.exp(-(((d - r) / width) ** 2)))
    # knife scratches (pale and dark), pencil and marker lines, specks of dirt, chips, ink dots
    img = mix(img, (0.92, 0.87, 0.78), 0.20 * _blur(_strokes(rng, s, 60, (10, 80)), 1) * 2.0)
    img = mix(img, (0.45, 0.35, 0.26), 0.30 * _blur(_strokes(rng, s, 45, (8, 50)), 1) * 2.0)
    img = mix(img, (0.33, 0.30, 0.28), 0.45 * _blur(_strokes(rng, s, 8, (40, 160), segments=3), 1) * 2.0)
    img = mix(img, (0.32, 0.23, 0.16), 0.5 * _blur(_dots(rng, s, 90, (0.5, 1.6)), 1) * 1.5)
    img = mix(img, (0.44, 0.31, 0.20), 0.35 * _blur(_dots(rng, s, 12, (2.0, 4.5)), 1))
    img = mix(img, (0.90, 0.84, 0.74), 0.30 * _blur(_dots(rng, s, 50, (0.8, 2.5)), 1))
    img = mix(img, (0.26, 0.32, 0.52), 0.6 * _blur(_dots(rng, s, 4, (1.5, 3.5)), 1))
    # less saturated, as a board seen under neutral workshop light, with faint broad ply-layer banding
    luma = img @ np.array((0.299, 0.587, 0.114))
    img = 0.86 * img + 0.14 * luma[..., None]
    img *= (1 + 0.012 * np.sin(yy * (2 * math.pi / 23.0) + 4.0 * noise(rng, s, (6, 40))))[..., None]
    # Short dragged scuffs and small dark oil spots have sharper boundaries
    # than the broad worn areas underneath. Keep their scale in millimetres.
    specks = _dots(rng, s, 420, (0.25, 1.0))
    drips = _dots(rng, s, 62, (1.0, 5.0))
    img = mix(img, (0.30, 0.20, 0.11), 0.45 * specks + 0.3 * drips + 0.17 * _blur(drips, 2))
    img = mix(img, (0.34, 0.26, 0.19), 0.27 * _strokes(rng, s, 220, (2, 28), segments=3))
    return np.clip(img, 0.0, 1.0)


def kraft(seed: int, rows: int = 160, cols: int = 512) -> np.ndarray:
    """Outer face of a single-wall corrugated kraft box, about 1.8 px per mm; row 0 is the wall's top edge.

    Faint vertical flutes, mottling, scuffs and grime towards the bottom, and a ragged band along the top
    where the liner is worn and torn and the fluting shows through (lighter)."""
    rng = np.random.default_rng(seed)
    s = (rows, cols)
    img = np.ones(s + (3,)) * np.array((0.60, 0.48, 0.34))
    flutes = np.sin(np.arange(cols) * (2 * math.pi / 7.0))
    img *= (1 + 0.025 * flutes[None, :] + 0.06 * noise(rng, s, (4, 10)) + 0.025 * noise(rng, s, (20, 64)))[..., None]
    img = mix(img, (0.70, 0.59, 0.44), 0.3 * smooth(0.3, 0.9, noise(rng, s, (5, 14))))
    rr = np.arange(rows)[:, None] / rows
    img = mix(img, (0.42, 0.34, 0.25), 0.25 * smooth(0.55, 1.0, rr + 0.2 * noise(rng, s, (6, 20))))
    img = scratches(rng, img, cols // 8, 0.05)
    # worn top edge: a pale cut edge of 1-3 px, and torn patches where the fluting shows (down to ~5 mm)
    edge = 1.5 + 1.2 * noise(rng, (1, cols), (1, 40))[0]
    tear = np.maximum(0.0, noise(rng, (1, cols), (1, 18))[0] - 0.35) * 18.0
    depth = edge + tear * (0.6 + 0.4 * noise(rng, (1, cols), (1, 90))[0])
    row = np.arange(rows)[:, None]
    band = smooth(0.5, -0.5, row - depth[None, :])
    fibre = (0.82, 0.70, 0.52)
    img = mix(img, fibre, band * (0.75 + 0.25 * np.abs(flutes)[None, :]))
    return np.clip(img, 0.0, 1.0)


def kraft_inside(seed: int, rows: int = 128, cols: int = 256) -> np.ndarray:
    """Inner face of the box walls: kraft in its own shade, darker towards the floor and the corners
    (painted ambient occlusion). Columns run across the wall (0 and 1 are the corners), rows from the
    top (z = 85 mm) to the floor."""
    rng = np.random.default_rng(seed)
    s = (rows, cols)
    img = np.ones(s + (3,)) * np.array((0.42, 0.33, 0.24))
    img *= (1 + 0.05 * noise(rng, s, (4, 8)) + 0.02 * noise(rng, s, (16, 40)))[..., None]
    img *= (1 + 0.02 * np.sin(np.arange(cols) * (2 * math.pi / 5.0)))[None, :, None]
    z = 1.0 - np.arange(rows)[:, None] / (rows - 1)  # 1 at the top, 0 at the floor
    u = np.arange(cols)[None, :] / (cols - 1)
    ao = (0.42 + 0.58 * smooth(0.0, 0.75, z)) * (0.62 + 0.38 * smooth(0.0, 0.14, np.minimum(u, 1 - u)))
    img = img * ao[..., None]
    return np.clip(scratches(rng, img, cols // 10, 0.03), 0.0, 1.0)


def carton_floor(seed: int, size: int = 512) -> np.ndarray:
    """Floor of the box inside: dark, worn kraft darkening into the walls (painted ambient occlusion)."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones(s + (3,)) * np.array((0.31, 0.25, 0.18))
    img *= (1 + 0.07 * noise(rng, s, (5, 5)) + 0.03 * noise(rng, s, (30, 30)))[..., None]
    img = mix(img, (0.30, 0.25, 0.20), 0.35 * smooth(0.3, 1.0, noise(rng, s, (7, 7))))
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    img = img * (0.50 + 0.50 * np.clip(edge / 0.25, 0, 1) ** 0.8)[..., None]
    # Two bottom flaps meet along the long axis. The crushed fold has
    # a thin dark gap, a pale torn liner and a faintly lighter kraft tape.
    seam = xx - 0.5 + 0.0015 * noise(rng, s, (50, 1))
    tape = smooth(0.10, 0.098, np.abs(seam))
    corrugation = np.sin(2 * np.pi * (yy * 34 + 0.1 * noise(rng, s, (8, 4))))
    img *= (1 + 0.06 * tape + 0.025 * corrugation + 0.04 * rng.standard_normal(s))[..., None]
    img *= (1 - 0.48 * np.exp(-((seam / 0.003) ** 2)) + 0.20 * np.exp(-(((seam + 0.005) / 0.002) ** 2)))[..., None]
    return np.clip(scratches(rng, img, size // 5, 0.025), 0.0, 1.0)


def plastic(seed: int, size: int = 256, base: tuple[float, float, float] = (0.34, 0.35, 0.37)) -> np.ndarray:
    """Matt injection-moulded plastic with fine mottling and a few scuffs."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array(base)
    img *= (1 + 0.05 * noise(rng, s, (8, 8)) + 0.03 * noise(rng, s, (64, 64)))[..., None]
    return np.clip(scratches(rng, img, size // 5, 0.05), 0.0, 1.0)


def orange_plastic(seed: int, size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.ones((size, size, 3)) * np.array((0.93, 0.45, 0.12))
    img *= (1 + 0.05 * noise(rng, (size, size), (6, 6)))[..., None]
    return np.clip(img, 0.0, 1.0)


def _greek(draw, rng: np.random.Generator, x0: float, x1: float, y: float, h: float, ink, gap: float) -> None:
    """One line of greeked print: word-like dark bars of random lengths (no letters)."""
    x = x0
    while x < x1:
        w = rng.uniform(1.5, 7.0) * h
        if x + w > x1:
            break
        draw.rectangle([x, y, x + w, y + h], fill=ink)
        x += w + gap


def _pictogram(draw, kind: int, x: float, y: float, w: float, h: float, ink) -> None:
    """A small line drawing of the screw the compartment takes; its length tells the three types apart."""
    cy = y + h / 2
    t = max(h * 0.11, 1.0)
    head = 0.14 * w
    end = x + (0.40, 0.62, 0.94)[kind] * w
    draw.rectangle([x + 0.04 * w, cy - 2.4 * t, x + 0.04 * w + head, cy + 2.4 * t], outline=ink, width=2)
    draw.rectangle([x + 0.04 * w + head, cy - t, end, cy + t], outline=ink, width=2)
    for k in range(int((end - x - 0.04 * w - head) / (2.2 * t))):
        xx = x + 0.04 * w + head + (k + 0.5) * 2.2 * t
        draw.line([(xx, cy - t), (xx + t, cy + t)], fill=ink, width=1)


def _size_mark(draw, kind: int, x: float, y: float, height: float, ink) -> None:
    """Small stencil for M3 × length, independent of the system's installed fonts."""
    from deploybench.tasks.screw_sorting.assets.screws import SCREW_TYPES

    glyphs = {
        "M": [(0, 6), (0, 0), (2, 3), (4, 0), (4, 6)],
        "3": [(0, 0), (4, 0), (2, 3), (4, 3), (4, 6), (0, 6)],
        "x": [(0, 2), (4, 6), (2, 4), (0, 6), (4, 2)],
        "1": [(1, 2), (3, 0), (3, 6)],
        "2": [(0, 0), (4, 0), (4, 3), (0, 3), (0, 6), (4, 6)],
        "4": [(3, 6), (3, 0), (0, 4), (4, 4)],
        "0": [(0, 0), (4, 0), (4, 6), (0, 6), (0, 0)],
    }
    unit = height / 6
    for char in f"M3x{round(SCREW_TYPES[kind].shank_len * 1000)}":
        draw.line(
            [(x + dx * unit, y + dy * unit) for dx, dy in glyphs[char]],
            fill=ink,
            width=max(1, round(unit)),
            joint="curve",
        )
        x += unit * 6


def bin_label(seed: int, kind: int, rows: int = 150, cols: int = 384) -> np.ndarray:
    """White printed label of a compartment (about 72 x 28 mm): a nominal size, greeked print,
    a part pictogram and a simulated bar code. Drawn at twice the size
    and reduced, so the print is crisp."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    W, H = 2 * cols, 2 * rows
    img = Image.new("RGB", (W, H), (238, 238, 234))
    d = ImageDraw.Draw(img)
    ink, grey = (36, 38, 42), (110, 112, 118)
    d.rectangle([3, 3, W - 4, H - 4], outline=(185, 186, 188), width=3)
    _size_mark(d, kind, 0.05 * W, 0.095 * H, 0.22 * H, ink)
    # body text: three lines of small print, left column
    for k, y in enumerate((0.36, 0.47, 0.58)):
        _greek(d, rng, 0.04 * W, (0.52 if k < 2 else 0.40) * W, y * H, 0.045 * H, grey if k else ink, 0.010 * W)
    d.rectangle([0.56 * W, 0.10 * H, 0.96 * W, 0.46 * H], outline=grey, width=2)
    _pictogram(d, kind, 0.57 * W, 0.12 * H, 0.38 * W, 0.32 * H, ink)
    # bar code and a last line of small print
    x = 0.56 * W
    while x < 0.96 * W:
        bw = rng.choice((2.0, 2.0, 4.0, 6.0))
        if rng.random() < 0.62:
            d.rectangle([x, 0.56 * H, x + bw - 1, 0.86 * H], fill=ink)
        x += bw
    _greek(d, rng, 0.04 * W, 0.46 * W, 0.74 * H, 0.04 * H, grey, 0.008 * W)
    _greek(d, rng, 0.04 * W, 0.30 * W, 0.84 * H, 0.04 * H, grey, 0.008 * W)
    img = img.resize((cols, rows), Image.Resampling.LANCZOS)
    out = np.asarray(img, dtype=float) / 255.0
    return np.clip(out * (1 + 0.015 * noise(rng, (rows, cols), (3, 6)))[..., None], 0.0, 1.0)


def lid_label(seed: int, rows: int = 48, cols: int = 224) -> np.ndarray:
    """Small white strip on an orange lid: a simulated stock bar code."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (2 * cols, 2 * rows), (242, 242, 238))
    d = ImageDraw.Draw(img)
    d.rectangle([2, 2, 2 * cols - 3, 2 * rows - 3], outline=(170, 170, 170), width=2)
    for x in range(cols // 4, 7 * cols // 4, 6):
        d.rectangle([x, 0.8 * rows, x + int(rng.integers(1, 5)), 1.55 * rows], fill=(54, 52, 49))
    _greek(d, rng, 0.25 * cols, 1.75 * cols, 0.35 * rows, 0.18 * rows, (85, 85, 86), 0.03 * cols)
    return np.asarray(img.resize((cols, rows), Image.Resampling.LANCZOS), dtype=float) / 255.0


def compartment_floor(seed: int, rows: int = 256, cols: int = 128) -> np.ndarray:
    """Floor of an empty compartment (rows along the depth, columns across): dark plastic with scuffs."""
    rng = np.random.default_rng(seed)
    s = (rows, cols)
    img = np.ones(s + (3,)) * np.array((0.21, 0.22, 0.235))
    img *= (1 + 0.08 * noise(rng, s, (6, 3)) + 0.04 * noise(rng, s, (40, 20)))[..., None]
    img = scratches(rng, img, 48, 0.035)
    # Two circular ejector-pin marks moulded flush with the resting plane.
    yy, xx = np.mgrid[0:rows, 0:cols]
    for y in (0.18, 0.83):
        d = np.hypot(xx - cols / 2, yy - y * rows)
        img *= (1 - 0.24 * np.exp(-((d - 6) ** 2)) + 0.13 * np.exp(-((d - 7.3) ** 2)))[..., None]
    edge = np.minimum(np.minimum(xx, cols - 1 - xx) / (0.15 * cols), np.minimum(yy, rows - 1 - yy) / (0.08 * rows))
    return np.clip(img * (0.55 + 0.45 * np.clip(edge, 0, 1) ** 0.7)[..., None], 0.0, 1.0)


def concrete(seed: int, size: int = 512) -> np.ndarray:
    """Workshop floor: light-grey sealed concrete with trowel marks, stains and a yellow safety line."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array((0.47, 0.47, 0.46))
    img *= (1 + 0.07 * noise(rng, s, (5, 5)) + 0.04 * noise(rng, s, (24, 24)) + 0.03 * noise(rng, s, (96, 96)))[
        ..., None
    ]
    img = mix(img, (0.30, 0.29, 0.27), 0.35 * smooth(0.5, 1.1, noise(rng, s, (4, 4)) + 0.5 * noise(rng, s, (13, 13))))
    img[:, : size // 48] = (0.85, 0.70, 0.12) * (0.9 + 0.1 * rng.random((size, size // 48, 1)))  # safety line
    return scratches(rng, img, size // 2, 0.03)


def board_edge(rows: int = 16, cols: int = 64, flutes: int = 2, ss: int = 4) -> np.ndarray:
    """One tile of the cut edge of single-wall corrugated board, repeated along the edge: rows run across the
    board's thickness (the tile spans it), columns along the edge with ``flutes`` waves. Two pale liners, the
    wavy medium between them, and the openings of the flutes, which read dark. Drawn ``ss`` times larger and
    averaged down."""
    h, w = rows * ss, cols * ss
    across = np.repeat(((np.arange(h) + 0.5) / h)[:, None], w, axis=1)
    along = np.repeat(((np.arange(w) + 0.5) / w)[None, :], h, axis=0)
    img = np.ones((h, w, 3)) * (0.30, 0.22, 0.14)
    img[np.abs(across - (0.5 + 0.27 * np.sin(2 * np.pi * flutes * along))) < 0.11] = (0.68, 0.55, 0.38)
    img[(across < 0.17) | (across > 0.83)] = (0.79, 0.67, 0.49)
    return img.reshape(rows, ss, cols, ss, 3).mean(axis=(1, 3))


def plywood_edge(seed: int, rows: int = 48, cols: int = 256, plies: int = 9) -> np.ndarray:
    """Edge of a plywood bench top: rows run across the thickness (row 0 at the top face), columns along the
    edge. Plies alternate between pale long grain and darker end grain; thin glue lines between them; worn and
    a little dirty towards the top, where hands and parts rub."""
    rng = np.random.default_rng(seed)
    s = (rows, cols)
    v = (np.arange(rows) + 0.5) / rows
    ply = np.minimum((v * plies).astype(int), plies - 1)
    tone = np.where(ply % 2 == 0, 1.0, 0.80)[:, None] * np.ones(s)
    img = np.ones(s + (3,)) * np.array((0.74, 0.60, 0.42)) * tone[..., None]
    img *= (1 + 0.06 * noise(rng, s, (2, 40)) + 0.04 * noise(rng, s, (plies, 6)))[..., None]
    glue = np.abs((v * plies) % 1.0 - 0.5) > 0.44
    img[glue] *= 0.72
    img = mix(img, (0.42, 0.33, 0.24), 0.30 * smooth(0.25, 1.0, noise(rng, s, (2, 9))) * (1 - v)[:, None])
    return np.clip(img, 0.0, 1.0)
