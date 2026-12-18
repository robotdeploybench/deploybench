"""Seeded procedural textures for simulated workcells.

The colour maps approximate brushed steel and painted panels without sampling plant footage.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def noise(rng: np.random.Generator, shape: tuple[int, int], cells: tuple[int, int]) -> np.ndarray:
    """Smooth value noise in [-1, 1]; ``cells`` (rows, cols) sets the feature size."""
    (h, w), (cy, cx) = shape, cells
    g = rng.uniform(-1.0, 1.0, (cy + 1, cx + 1))
    y, x = np.linspace(0, cy, h, endpoint=False), np.linspace(0, cx, w, endpoint=False)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = y - iy, x - ix
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None, :]
    if cy <= h:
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


def save_map(path: Path, img: np.ndarray) -> Path:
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
