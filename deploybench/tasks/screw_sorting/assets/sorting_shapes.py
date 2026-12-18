"""Shapes for the drawn layer of the screw-sorting fixtures (NumPy only; looks, never collision).

``meshkit`` gives rounded boxes, chamfered cylinders and plates; this module adds what the bin, the box, the bench
and the workshop room need on top of it: outlines with rounded corners, slabs whose rims are eased on both faces
(moulded plastic walls), shapes turned by any angle, and a mesh with texture coordinates. Shapes are (vertices,
faces) pairs as in ``meshkit``; vertices that faces share shade smoothly, so an eased rim reads soft and a flat face
stays flat because it is much larger than the rim.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

Shape = tuple[np.ndarray, np.ndarray]


def rotation(axis: str, degrees: float) -> np.ndarray:
    """Rotation matrix about ``axis`` ("x", "y" or "z")."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# a slab's own (x, y, z) to fixture axes: its thickness (z) along -y and its y up; or its thickness along x
UPRIGHT_XZ = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
UPRIGHT_YZ = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def placed(shape: Shape, rot: np.ndarray | None = None, pos: Sequence[float] = (0.0, 0.0, 0.0)) -> Shape:
    """``shape`` turned by the matrix ``rot`` about its own origin, then moved to ``pos``."""
    verts, faces = shape
    verts = np.asarray(verts, float)
    if rot is not None:
        verts = verts @ np.asarray(rot, float).T
    return verts + np.asarray(pos, float), faces


def round_corners(polygon: np.ndarray, radii: Sequence[float] | float, segments: int = 4) -> np.ndarray:
    """Convex counter-clockwise ``polygon`` (n, 2) with each corner replaced by an arc of its radius (0 keeps it)."""
    polygon = np.asarray(polygon, float)
    n = len(polygon)
    radii = [float(radii)] * n if np.isscalar(radii) else list(radii)
    points: list[np.ndarray] = []
    for k in range(n):
        p, r = polygon[k], radii[k]
        a = polygon[k - 1] - p
        b = polygon[(k + 1) % n] - p
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        half = math.acos(float(np.clip(a @ b, -1.0, 1.0))) / 2  # half the interior angle
        if r <= 0:
            points.append(p)
            continue
        reach = min(r / math.tan(half), 0.45 * la, 0.45 * lb)  # along each edge
        r = reach * math.tan(half)
        bisector = (a + b) / np.linalg.norm(a + b)
        centre = p + bisector * r / math.sin(half)
        start, end = p + a * reach - centre, p + b * reach - centre
        a0 = math.atan2(start[1], start[0])
        sweep = (math.atan2(end[1], end[0]) - a0) % (2 * math.pi)
        for t in np.linspace(0.0, 1.0, segments + 1):
            ang = a0 + sweep * t
            points.append(centre + r * np.array([math.cos(ang), math.sin(ang)]))
    return np.array(points)


def inset(polygon: np.ndarray, distance: float) -> np.ndarray:
    """Convex counter-clockwise ``polygon`` with every edge moved inward by ``distance``."""
    polygon = np.asarray(polygon, float)
    prev_edge = polygon - np.roll(polygon, 1, axis=0)
    next_edge = np.roll(polygon, -1, axis=0) - polygon

    def inward(e: np.ndarray) -> np.ndarray:
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        return np.stack([-e[:, 1], e[:, 0]], axis=1)

    n1, n2 = inward(prev_edge), inward(next_edge)
    scale = 1.0 + np.sum(n1 * n2, axis=1, keepdims=True)
    return polygon + distance * (n1 + n2) / np.maximum(scale, 0.2)


def eased_slab(outline: np.ndarray, thickness: float, ease: float) -> Shape:
    """Convex counter-clockwise ``outline`` extruded along z from ``-thickness / 2`` to ``thickness / 2``, the rim
    of both faces cut back by ``ease``. All vertices are shared: the rims shade soft, as on a moulded part."""
    outline = np.asarray(outline, float)
    n = len(outline)
    e = min(ease, thickness * 0.45)
    inner = inset(outline, e)
    h = thickness / 2
    rings = [(inner, -h), (outline, -h + e), (outline, h - e), (inner, h)]
    verts = [np.concatenate([poly, np.full((n, 1), z)], axis=1) for poly, z in rings]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = a + n, b + n
            faces += [(a, b, d), (a, d, c)]
    centre = outline.mean(axis=0)
    verts.append(np.array([[*centre, -h], [*centre, h]]))
    low, high = 4 * n, 4 * n + 1
    for j in range(n):
        faces.append((low, (j + 1) % n, j))
        faces.append((high, 3 * n + j, 3 * n + (j + 1) % n))
    return np.concatenate(verts), np.array(faces)


class UvMesh:
    """Triangles with texture coordinates, written as an OBJ. ``grid`` adds a (rows x cols) patch of points whose
    vertices are shared inside the patch (smooth) and never with another patch (a sharp edge between patches)."""

    def __init__(self) -> None:
        self.verts: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.faces: list[tuple[int, int, int]] = []
        self._count = 0

    def grid(self, points: np.ndarray, uvs: np.ndarray, flip: bool = False) -> None:
        """``points`` (rows, cols, 3) and ``uvs`` (rows, cols, 2). Faces are counter-clockwise seen from the side
        towards which (column direction) x (row direction) points; ``flip`` turns them over."""
        points, uvs = np.asarray(points, float), np.asarray(uvs, float)
        rows, cols = points.shape[:2]
        base = self._count
        self.verts.append(points.reshape(-1, 3))
        self.uvs.append(uvs.reshape(-1, 2))
        self._count += rows * cols
        for i in range(rows - 1):
            for j in range(cols - 1):
                a, b = base + i * cols + j, base + i * cols + j + 1
                c, d = a + cols, b + cols
                self.faces += [(a, d, b), (a, c, d)] if flip else [(a, b, d), (a, d, c)]

    def fan(self, centre, rim: np.ndarray, centre_uv, rim_uv: np.ndarray, flip: bool = False) -> None:
        """A closed fan from ``centre`` to the loop ``rim`` (counter-clockwise seen from the front)."""
        rim = np.asarray(rim, float)
        base, n = self._count, len(rim)
        self.verts.append(np.concatenate([np.asarray(centre, float)[None], rim]))
        self.uvs.append(np.concatenate([np.asarray(centre_uv, float)[None], np.asarray(rim_uv, float)]))
        self._count += n + 1
        for j in range(n):
            a, b = base + 1 + j, base + 1 + (j + 1) % n
            self.faces.append((base, b, a) if flip else (base, a, b))

    def vertices(self) -> np.ndarray:
        return np.concatenate(self.verts)

    def write(self, path: Path) -> Path:
        v, t = np.concatenate(self.verts), np.concatenate(self.uvs)
        f = np.array(self.faces)
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
        lines += [f"vt {a:.5f} {1.0 - b:.5f}" for a, b in t]  # MuJoCo's OBJ reader flips v
        lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in f[area > 1e-12]]
        path.write_text("\n".join(lines) + "\n")
        return path
