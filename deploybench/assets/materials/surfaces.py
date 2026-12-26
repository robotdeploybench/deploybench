"""Artistic (not measured) surface textures of the machine and the robot station.

Visual only. Every image is drawn by code from a fixed seed: nothing is sampled from plant
footage. MuJoCo's renderer has no PBR or environment reflections, so brushed streaks, the light
and dark bands of polished steel, water, dirt and leaf scraps are painted into colour textures.

``cube`` textures go on box and cylinder geoms (the same square on all six faces); the plate and
deck images are planar maps for their visual meshes, with image row along +y and column along +x.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def noise(
    rng: np.random.Generator,
    shape: tuple[int, int],
    cells: tuple[int, int],
    *,
    region: tuple[slice, slice] | None = None,
) -> np.ndarray:
    """Smooth value noise in [-1, 1]; ``cells`` (rows, cols) sets the feature size."""
    (h, w), (cy, cx) = shape, cells
    g = rng.uniform(-1.0, 1.0, (cy + 1, cx + 1))
    y, x = np.linspace(0, cy, h, endpoint=False), np.linspace(0, cx, w, endpoint=False)
    if region is not None:
        # Crop after the full grid draw and linspace so a patch is bit-identical to a slice.
        y, x = y[region[0]], x[region[1]]
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = y - iy, x - ix
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None, :]
    if cy <= len(y):
        # Interpolate each lattice row once. Indexing makes private copies for the vertical blend.
        rows = g[:, ix] * (1 - fx) + g[:, ix + 1] * fx
        a, b = rows[iy], rows[iy + 1]
    else:
        # Downsampling a tall grid must not allocate an intermediate of (cy + 1) * w pixels.
        a = g[np.ix_(iy, ix)] * (1 - fx) + g[np.ix_(iy, ix + 1)] * fx
        b = g[np.ix_(iy + 1, ix)] * (1 - fx) + g[np.ix_(iy + 1, ix + 1)] * fx
    a *= 1 - fy
    b *= fy
    a += b
    return a


def smooth(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(base: np.ndarray, colour, weight: np.ndarray) -> np.ndarray:
    w = np.clip(weight, 0.0, 1.0)[..., None]
    return base * (1 - w) + np.asarray(colour) * w


def _save(path: Path, img: np.ndarray) -> Path:
    from PIL import Image

    Image.fromarray((np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)).save(path, optimize=True)
    return path


def scratches(rng: np.random.Generator, img: np.ndarray, n: int, strength: float) -> np.ndarray:
    """Thin straight scratches, lighter or darker than the metal."""
    h, w = img.shape[:2]
    for _ in range(n):
        length = int(rng.uniform(0.03, 0.25) * w)
        angle = rng.normal(math.pi / 2, 0.7)
        t = np.arange(length)
        x = (rng.uniform(0, w) + t * math.cos(angle)).astype(int) % w
        y = (rng.uniform(0, h) + t * math.sin(angle)).astype(int) % h
        img[y, x] += rng.choice((-1.0, 1.0)) * strength * rng.uniform(0.4, 1.0)
    return img


def brushed(seed: int, size: int, base: tuple[float, float, float], streak: float, grime: float) -> np.ndarray:
    """Brushed stainless with a vertical grain, soft stains and scratches."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    tone = 1 + streak * (0.6 * noise(rng, s, (3, size // 3)) + 0.4 * noise(rng, s, (2, 24)))
    img = np.ones((size, size, 3)) * base * tone[..., None]
    img = mix(img, (0.30, 0.27, 0.21), grime * smooth(0.1, 0.9, noise(rng, s, (6, 6)) + 0.4 * noise(rng, s, (24, 24))))
    return scratches(rng, img, size // 4, 0.10)


def drum_bands(seed: int, size: int) -> np.ndarray:
    """Polished drum: vertical light and dark bands (what the plant's lamps leave on it). The
    pattern repeats three times around; column 0 faces the loading station."""
    rng = np.random.default_rng(seed)
    u = (np.linspace(0.0, 3.0, size, endpoint=False)) % 1.0
    level = np.full(size, 0.56)
    for centre, width, gain in (
        (0.04, 0.035, 0.42), (0.13, 0.05, -0.30), (0.29, 0.09, 0.14), (0.45, 0.06, -0.26),
        (0.60, 0.022, 0.38), (0.74, 0.08, 0.16), (0.88, 0.045, -0.28),
    ):  # fmt: skip
        distance = np.minimum(np.abs(u - centre), 1 - np.abs(u - centre))
        level += gain * np.exp(-((distance / width) ** 2))
    img = np.ones((size, size, 3)) * (level[None, :, None] * np.array([1.0, 1.0, 0.98]))
    img *= (1 + 0.07 * noise(rng, (size, size), (2, size // 3)))[..., None]
    wet = noise(rng, (size, size), (14, 14)) + 0.5 * noise(rng, (size, size), (48, 48))
    foot = smooth(0.70, 1.0, np.linspace(0, 1, size))[:, None]  # splashed lower edge
    img = mix(img, (0.24, 0.21, 0.13), foot * smooth(0.0, 0.8, wet))
    return scratches(rng, img, size // 6, 0.12)


def painted_panel(seed: int, size: int) -> np.ndarray:
    """Off-white painted front panel with faint stains."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * (0.80, 0.80, 0.75)
    img *= (1 + 0.025 * noise(rng, s, (5, 5)) + 0.012 * noise(rng, s, (60, 60)))[..., None]
    img = mix(img, (0.52, 0.46, 0.30), 0.18 * smooth(0.45, 1.0, noise(rng, s, (9, 9)) + 0.5 * noise(rng, s, (33, 33))))
    return scratches(rng, img, size // 10, 0.06)


def _debris(rng, img, x, y, centres: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Cut leaf scraps: small tapered ellipses (x, y are the pixel coordinates in metres)."""
    px = abs(x[0, 1] - x[0, 0])
    colours = ((0.36, 0.42, 0.17), (0.48, 0.52, 0.27), (0.23, 0.26, 0.10), (0.30, 0.21, 0.09))
    for (cx, cy), r in zip(centres, sizes, strict=True):
        i, j = int((cy - y[0, 0]) / px), int((cx - x[0, 0]) / px)
        k = int(r / px) + 2
        window = (slice(max(i - k, 0), max(i + k, 0)), slice(max(j - k, 0), max(j + k, 0)))
        if img[window].size == 0:
            continue
        a = rng.uniform(0, math.pi)
        dx, dy = x[window] - cx, y[window] - cy
        along, across = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
        d = np.sqrt((along / r) ** 2 + (across / (r * rng.uniform(0.25, 0.55))) ** 2)
        img[window] = mix(img[window], colours[rng.integers(len(colours))], 1 - smooth(0.7, 1.1, d))
    return img


def _wet_metal(rng, shape: tuple[int, int], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    img = np.ones((*shape, 3)) * (0.60, 0.61, 0.60)
    img *= (1 + 0.09 * noise(rng, shape, (7, 7)) + 0.05 * noise(rng, shape, (90, 90)))[..., None]
    wet = noise(rng, shape, (11, 11)) + 0.5 * noise(rng, shape, (37, 37))
    img = mix(img, (0.30, 0.30, 0.26), 0.75 * smooth(0.15, 0.55, wet))  # standing water
    img = mix(img, (0.88, 0.89, 0.88), 0.55 * smooth(0.55, 1.0, -wet))  # sheen
    specks = noise(rng, shape, (shape[0] // 5, shape[1] // 5))
    return mix(img, (0.25, 0.22, 0.10), 0.8 * smooth(0.55, 0.75, specks))


def plate_map(
    seed: int, size: int, radius: float, hole_centres: np.ndarray, hole_r: float, drum_radius: float
) -> np.ndarray:
    """The rotating plate: wet steel, a raised ring around every hole, scraps and dirt."""
    rng = np.random.default_rng(seed)
    axis = (np.arange(size) + 0.5) / size * 2 * radius - radius
    x, y = np.meshgrid(axis, axis)
    r = np.hypot(x, y)
    img = _wet_metal(rng, (size, size), x, y)
    img *= (1 + 0.05 * np.sin(r * 1400.0) * smooth(-0.2, 0.8, noise(rng, (size, size), (5, 5))))[..., None]
    for cx, cy in hole_centres:
        d = np.hypot(x - cx, y - cy) - hole_r
        img = mix(img, (0.17, 0.16, 0.11), 0.85 * np.exp(-(((d - 0.013) / 0.0022) ** 2)))  # gap outside the ring
        img = mix(img, (0.86, 0.87, 0.86), 0.80 * np.exp(-(((d - 0.0070) / 0.0030) ** 2)))  # raised ring
        img = mix(img, (0.20, 0.19, 0.13), 0.70 * np.exp(-(((d - 0.0008) / 0.0020) ** 2)))  # opening edge
    img = mix(img, (0.20, 0.18, 0.10), 0.7 * np.exp(-(((r - drum_radius - 0.006) / 0.008) ** 2)))  # dirt at the drum
    n = 300
    rad = np.concatenate(
        [drum_radius + np.abs(rng.normal(0, 0.016, n * 2 // 3)), rng.uniform(drum_radius, radius, n - n * 2 // 3)]
    )
    ang = rng.uniform(0, 2 * math.pi, n)
    centres = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
    img = _debris(rng, img, x, y, centres, rng.uniform(0.0015, 0.0065, n))
    shade = 1.0 - 0.45 * np.exp(-np.maximum(r - drum_radius, 0.0) / 0.022)  # contact shadow at the drum's foot
    return img * shade[..., None]


def deck_map(seed: int, width: int, x_range: tuple[float, float], y_range: tuple[float, float]) -> np.ndarray:
    """The fixed deck: wet steel with scraps gathered in the front corners."""
    rng = np.random.default_rng(seed)
    px = (y_range[1] - y_range[0]) / width
    height = width
    xs = x_range[0] + (np.arange(width) + 0.5) * (x_range[1] - x_range[0]) / width
    ys = y_range[0] + (np.arange(height) + 0.5) * px
    x, y = np.meshgrid(xs, ys)
    img = _wet_metal(rng, (height, width), x, y)
    centres = [np.c_[rng.uniform(*x_range, 60), rng.uniform(*y_range, 60)]]
    for side in (-1.0, 1.0):
        centres.append(np.c_[rng.normal(x_range[1] - 0.07, 0.025, 70), rng.normal(side * 0.46, 0.035, 70)])
    c = np.vstack(centres)
    return _debris(rng, img, x, y, c, rng.uniform(0.002, 0.008, len(c)))


def write_cube_textures(directory: Path) -> dict[str, Path]:
    """The square textures used on boxes and cylinders."""
    images = {
        "cabinet": brushed(11, 512, (0.60, 0.60, 0.60), 0.055, 0.12),
        "bright": brushed(12, 256, (0.74, 0.75, 0.75), 0.05, 0.08),
        "tray": brushed(13, 256, (0.38, 0.38, 0.35), 0.10, 0.55),
        "drum": drum_bands(14, 512),
        "panel": painted_panel(15, 512),
    }
    return {name: _save(directory / f"tex_{name}.png", img) for name, img in images.items()}


def save_map(path: Path, img: np.ndarray) -> Path:
    return _save(path, img)
