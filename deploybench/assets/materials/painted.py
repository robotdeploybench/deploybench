"""Painted detail for the camshaft cell (artistic, drawn by code from fixed seeds; nothing comes from footage).

MuJoCo's renderer has no ambient occlusion, no PBR and no environment reflections, so the look is
painted into colour textures: edge wear where paint has chipped, grime gathering in corners,
oil film and scuffs. ``cube`` textures go on box geoms (the same square on all six faces), so
the maps are tileable squares with the dirt concentrated at the borders.
"""

from __future__ import annotations

import numpy as np

from deploybench.assets.materials.surfaces import noise


def _edge(size: int, width: float) -> np.ndarray:
    """1 at the border of the square, falling to 0 over ``width`` (fraction of the side)."""
    t = np.linspace(0, 1, size)
    d = np.minimum(np.minimum(t, 1 - t)[:, None], np.minimum(t, 1 - t)[None, :])
    return np.exp(-d / width)


def painted_steel(seed: int, size: int, paint: tuple[float, float, float], wear: float = 0.5) -> np.ndarray:
    """Painted sheet steel: satin paint, chips at the edges showing bare steel and rust-brown primer,
    dark grime in the corners, scuffs and a few streaks."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array(paint)
    img *= (1 + 0.05 * noise(rng, s, (4, 4)) + 0.03 * noise(rng, s, (32, 32)))[..., None]
    edge = _edge(size, 0.04)
    chips = (rng.random(s) > 0.55) & (edge > 0.25 * (1 - wear))
    chip_noise = noise(rng, s, (24, 24)) > -0.1
    steel = np.array((0.52, 0.53, 0.55))
    primer = np.array((0.42, 0.24, 0.16))
    mix = rng.random(s)[..., None] > 0.5
    img = np.where((chips & chip_noise)[..., None], np.where(mix, steel, primer), img)
    img *= (1 - 0.35 * _edge(size, 0.10) ** 1.5)[..., None]  # grime and contact shadow towards the edges
    streak = np.clip(noise(rng, s, (2, 40)), 0, 1) * np.linspace(0.0, 0.25, size)[:, None]
    img *= (1 - streak)[..., None]
    scuff = rng.random(s) > 0.997
    img[scuff] = np.clip(img[scuff] * 1.5, 0, 1)
    return np.clip(img, 0.0, 1.0)


def worn_plate(seed: int, size: int, base: tuple[float, float, float]) -> np.ndarray:
    """Grey cover plate: satin, with weld-seam style dark borders, rivet rows and an oil film."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array(base)
    img *= (1 + 0.04 * noise(rng, s, (5, 5)))[..., None]
    img *= (1 - 0.3 * _edge(size, 0.05))[..., None]
    for k in (0.08, 0.92):  # rivet rows
        pos = int(k * size)
        for j in range(8, size, 24):
            img[max(pos - 2, 0) : pos + 2, max(j - 2, 0) : j + 2] *= 0.55
            img[max(j - 2, 0) : j + 2, max(pos - 2, 0) : pos + 2] *= 0.55
    oil = np.clip(noise(rng, s, (4, 4)) - 0.15, 0, 1)[..., None]
    img = img * (1 - 0.35 * oil) + np.array((0.17, 0.14, 0.08)) * 0.35 * oil
    return np.clip(img, 0.0, 1.0)


def black_plastic(seed: int, size: int) -> np.ndarray:
    """Moulded black dunnage: slightly bluish black, pale scuffs on the edges, a dull film of dust."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array((0.07, 0.07, 0.08))
    img *= (1 + 0.2 * noise(rng, s, (6, 6)))[..., None]
    scuff = (rng.random(s) > 0.985) & (_edge(size, 0.08) > 0.3)
    img[scuff] = 0.28
    img += 0.03 * np.clip(noise(rng, s, (3, 3)), 0, 1)[..., None]
    return np.clip(img, 0.0, 1.0)


def clean_paint(seed: int, size: int, paint: tuple[float, float, float]) -> np.ndarray:
    """Clean machine paint: an even satin colour, a faint orange peel and a little grime at the panel edges."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array(paint)
    img *= (1 + 0.025 * noise(rng, s, (6, 6)) + 0.015 * noise(rng, s, (48, 48)))[..., None]
    img *= (1 - 0.12 * _edge(size, 0.04))[..., None]
    return np.clip(img, 0.0, 1.0)
