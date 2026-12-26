"""Painted surfaces of the packing station (artistic, not measured; nothing derives from footage pixels).

Shared by the bench, the carton and the hall. Every image is drawn by code from a fixed seed. MuJoCo has
no ambient occlusion, so contact shadows, creases and wear are painted into the colour maps.

Cube textures map six square images onto a box (see ``assets.objects.product_box.model`` for the face
convention: ``front`` is +z, ``back`` -z, ``up`` +y, ``down`` -y, ``right`` +x, ``left`` -x). Helper
``rect_shadow`` and friends work in metres on a planar map.
"""

from __future__ import annotations

import numpy as np

from deploybench.assets.materials import surfaces

FACE_PX = 512  # side of the square images of a cube texture
_DUST_M = 0.0012  # band along the edge of a tape strip

noise = surfaces.noise  # re-exported for the packing generators
mix = surfaces.mix
smooth = surfaces.smooth


def plane_coords(
    size: int, u_range: tuple[float, float], v_range: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Metre coordinates of every pixel centre: ``u`` along the columns, ``v`` along the rows (row 0 = v_range[1])."""
    u = u_range[0] + (np.arange(size) + 0.5) / size * (u_range[1] - u_range[0])
    v = v_range[1] - (np.arange(size) + 0.5) / size * (v_range[1] - v_range[0])
    return np.meshgrid(u, v)


def rect_distance(uu: np.ndarray, vv: np.ndarray, u0: float, v0: float, u1: float, v1: float) -> np.ndarray:
    """Distance (m) from each point to the rectangle [u0, u1] x [v0, v1] (0 inside)."""
    du = np.maximum(np.maximum(u0 - uu, uu - u1), 0.0)
    dv = np.maximum(np.maximum(v0 - vv, vv - v1), 0.0)
    return np.hypot(du, dv)


def rect_shadow(
    img: np.ndarray, uu, vv, rect: tuple[float, float, float, float], reach: float, strength: float
) -> np.ndarray:
    """Darken around (and under) a rectangle with a soft contact shadow of ``reach`` metres."""
    d = rect_distance(uu, vv, *rect)
    return img * (1 - strength * np.exp(-((d / reach) ** 1.2)))[..., None]


def worn_mat(seed: int, size: int, base=(0.050, 0.265, 0.255)) -> np.ndarray:
    """Dark teal rubber bench mat, well used: greasy zones, chalky white scuffs wiped along the bench (rows),
    fine light and dark scratches, and specks of dried glue."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * base
    img *= (1 + 0.06 * noise(rng, s, (5, 5)) + 0.03 * noise(rng, s, (80, 80)))[..., None]
    img = mix(img, (0.02, 0.13, 0.13), 0.30 * smooth(0.5, 1.0, noise(rng, s, (7, 7))))  # darker, greasy zones
    # chalky scuffs: patches of streaks elongated along the bench (the direction hands and boxes slide)
    streaks = smooth(0.25, 0.95, noise(rng, s, (8, 200)) + 0.6 * noise(rng, s, (20, 420)))
    patches = smooth(0.35, 1.0, noise(rng, s, (6, 5)) + 0.5 * noise(rng, s, (20, 18)))
    img = mix(img, (0.56, 0.64, 0.62), 0.42 * streaks * patches)
    img = surfaces.scratches(rng, img, size, 0.06)
    img = surfaces.scratches(rng, img, size // 3, -0.05)
    # fine rubber grain and pitting (per-pixel, so it stays crisp in close-ups), slightly lighter on the high spots
    grain = rng.normal(0.0, 1.0, s)
    img *= (1 + 0.035 * grain + 0.05 * noise(rng, s, (size // 3, size // 3)))[..., None]
    # a faint fine ribbing across the mat, as on anti-fatigue rubber
    rows = np.arange(size)[:, None]
    img *= (1 + 0.018 * np.sin(rows * 2 * np.pi / max(4, size // 96)))[..., None]
    n = size * size // 900  # specks of dried glue and paper dust
    ys, xs = rng.integers(0, size, n), rng.integers(0, size, n)
    img[ys, xs] = img[ys, xs] * 0.3 + np.array((0.80, 0.84, 0.82)) * 0.7
    return img


def tape_strip(img: np.ndarray, uu, vv, rect, colour, rng: np.random.Generator, opacity: float = 0.85) -> np.ndarray:
    """A worn strip of tape (or the residue of one) over ``rect`` = (u0, v0, u1, v1) in metres."""
    out = img.copy()
    _blend_tape(out, uu, vv, rect, colour, rng, opacity, np.s_[:, :])
    return out


def tape_strip_on_plane(img: np.ndarray, uu, vv, rect, colour, rng: np.random.Generator, opacity: float = 0.85) -> None:
    """Paint in place on a plane_coords grid, including the dust just outside the tape."""
    u0, v0, u1, v1 = rect

    def span(axis, lo, hi):
        indices = np.flatnonzero((lo - axis < _DUST_M) & (axis - hi < _DUST_M))
        return slice(indices[0], indices[-1] + 1) if indices.size else slice(0, 0)

    region = span(vv[:, 0], v0, v1), span(uu[0], u0, u1)
    _blend_tape(img, uu, vv, rect, colour, rng, opacity, region)


def _blend_tape(img, uu, vv, rect, colour, rng, opacity, region):
    distance = rect_distance(uu[region], vv[region], *rect)
    inside = distance == 0
    # Even an empty patch must consume both noise grids for the next strip.
    coarse = noise(rng, uu.shape, (40, 40), region=region)[inside]
    fine = noise(rng, uu.shape, (120, 120), region=region)[inside]
    wear = smooth(0.2, 0.9, coarse + 0.5 * fine)
    alpha = opacity * (1 - 0.6 * wear)[:, None]
    patch = img[region]
    patch[inside] = patch[inside] * (1 - alpha) + np.broadcast_to(colour, img.shape)[region][inside] * alpha
    patch[(distance < _DUST_M) & ~inside] *= 0.7


def kraft(seed: int, size: int, flutes: int = 40) -> np.ndarray:
    """Corrugated kraft board: faint fluting lines, a gentle mottling and a few light scuffs.

    New board is an even light brown (the source cartons show no stains); the mottling is kept low so
    the faces do not read as water-stained.
    """
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * (0.68, 0.52, 0.33)
    flute = 0.025 * np.sin(np.linspace(0, 2 * np.pi * flutes, size))[None, :]
    img *= (1 + flute + 0.035 * noise(rng, s, (4, 4)) + 0.02 * noise(rng, s, (50, 50)))[..., None]
    img = mix(img, (0.55, 0.40, 0.24), 0.14 * smooth(0.45, 1.0, noise(rng, s, (7, 7)) + 0.5 * noise(rng, s, (30, 30))))
    return surfaces.scratches(rng, img, size // 8, 0.03)


def cut_edge(rows: int, cols: int, waves_c: int, waves_b: int, ss: int = 4) -> np.ndarray:
    """One tile of the cut edge of double-wall corrugated board, to be repeated along the edge.

    Rows run across the board's thickness (one tile spans it exactly), columns along the edge, with
    ``waves_c`` waves of the coarse (C) medium and ``waves_b`` of the finer (B) one, so the tile repeats
    seamlessly. Three light liners; the flute openings between them read dark, as on the cartons in the clips.
    Drawn ``ss`` x larger and averaged down (smooth wave edges).
    """
    h, w = rows * ss, cols * ss
    tt = np.repeat(((np.arange(h) + 0.5) / h)[:, None], w, axis=1)
    sx = np.repeat(((np.arange(w) + 0.5) / w)[None, :], h, axis=0)
    liner = (tt < 0.08) | (np.abs(tt - 0.47) < 0.035) | (tt > 0.92)
    wave_c = 0.27 + 0.15 * np.sin(2 * np.pi * waves_c * sx)
    wave_b = 0.715 + 0.13 * np.sin(2 * np.pi * waves_b * sx + 1.3)
    medium = (np.abs(tt - wave_c) < 0.05) | (np.abs(tt - wave_b) < 0.045)
    img = np.ones((h, w, 3)) * (0.16, 0.10, 0.05)  # the air gaps between the flutes read dark
    img[medium] = (0.66, 0.51, 0.33)
    img[liner] = (0.78, 0.63, 0.44)
    return img.reshape(rows, ss, cols, ss, 3).mean(axis=(1, 3))


def stamp(face: Face, u0: float, v0: float, w: float, h: float, ink=(78, 52, 34)) -> None:
    """A generic box maker's stamp (outline, a circle and a grid of short bars; no text) printed on kraft."""
    face.rounded(u0, v0, u0 + w, v0 + h, 0.12 * w, outline=ink, width=max(2, round(face._x(1.6))))
    r = 0.22 * w
    cu = u0 + w / 2
    face.ellipse(cu - r, v0 + 0.08 * h, cu + r, v0 + 0.08 * h + 2 * r, outline=ink, width=max(2, round(face._x(1.4))))
    face.polygon(
        [
            (cu - 0.5 * r, v0 + 0.08 * h + 1.3 * r),
            (cu + 0.5 * r, v0 + 0.08 * h + 1.3 * r),
            (cu, v0 + 0.08 * h + 0.5 * r),
        ],
        fill=ink,
    )
    rows, top = 4, v0 + 0.16 * h + 2 * r
    pitch = (v0 + h - top - 0.06 * h) / rows
    for k in range(rows):
        for c in range(2):
            a = u0 + 0.12 * w + c * 0.42 * w
            face.rect(a, top + k * pitch, a + 0.32 * w, top + k * pitch + 0.35 * pitch, fill=ink)


class Face:
    """A painted face of ``w`` x ``h`` millimetres stretched onto a square image (u right, v down, in mm)."""

    def __init__(self, w_mm: float, h_mm: float, base: tuple[int, int, int], size: int = FACE_PX) -> None:
        from PIL import Image, ImageDraw

        self.w, self.h, self.size = w_mm, h_mm, size
        self.image = Image.new("RGB", (size, size), base)
        self.draw = ImageDraw.Draw(self.image)

    def _x(self, u: float) -> float:
        return u / self.w * self.size

    def _y(self, v: float) -> float:
        return v / self.h * self.size

    def rect(self, u0, v0, u1, v1, fill=None, outline=None, width=1) -> None:
        self.draw.rectangle(
            [self._x(u0), self._y(v0), self._x(u1), self._y(v1)], fill=fill, outline=outline, width=width
        )

    def ellipse(self, u0, v0, u1, v1, fill=None, outline=None, width=1) -> None:
        self.draw.ellipse([self._x(u0), self._y(v0), self._x(u1), self._y(v1)], fill=fill, outline=outline, width=width)

    def rounded(self, u0, v0, u1, v1, r_mm: float, fill=None, outline=None, width=1) -> None:
        """Rectangle with rounded corners (radius in millimetres, measured along u)."""
        self.draw.rounded_rectangle(
            [self._x(u0), self._y(v0), self._x(u1), self._y(v1)],
            radius=self._x(r_mm),
            fill=fill,
            outline=outline,
            width=width,
        )

    def polygon(self, pts, fill) -> None:
        self.draw.polygon([(self._x(u), self._y(v)) for u, v in pts], fill=fill)

    def line(self, pts, fill, width_mm: float) -> None:
        """A polyline ``width_mm`` wide (measured along u)."""
        self.draw.line([(self._x(u), self._y(v)) for u, v in pts], fill=fill, width=max(1, round(self._x(width_mm))))

    def array(self) -> np.ndarray:
        return np.asarray(self.image, dtype=float) / 255.0

    def shade(self, edge_mm: float = 2.0, strength: float = 0.32) -> np.ndarray:
        """Image with the border darkened (a painted ambient-occlusion edge)."""
        arr = self.array()
        yy, xx = np.mgrid[0 : self.size, 0 : self.size]
        du = np.minimum(xx / self.size * self.w, (self.size - 1 - xx) / self.size * self.w)
        dv = np.minimum(yy / self.size * self.h, (self.size - 1 - yy) / self.size * self.h)
        d = np.minimum(du, dv)
        arr *= (1 - strength * np.exp(-((d / edge_mm) ** 1.5)))[..., None]
        return arr
