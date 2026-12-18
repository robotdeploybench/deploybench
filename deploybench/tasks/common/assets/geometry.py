"""Small triangle-mesh kit for fixtures that should look machined, not like stacked boxes (NumPy only).

Shapes are built by code and written as OBJ files without normals: MuJoCo then shades smoothly across vertices that
faces share and sharply where each face has its own. The helpers here use that on purpose: a rounded box shares all
its vertices (soft fillets, flat faces stay flat because they are much larger than the fillet facets); a cylinder
shares the vertices of its wall but not of its caps; a prism keeps every edge sharp.

Meshes are for looks only: whoever uses them supplies the collision shapes. No vendor or third-party geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from deploybench.tasks.common.assets.fixtures.tslot import triangulate

AXES = {
    "x": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),  # the shape's own z becomes x
    "y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),  # the shape's own z becomes y
    "z": np.eye(3),
}


class Mesh:
    """Triangles collected from several shapes: ``add`` appends a shape, moved and turned; ``write`` saves an OBJ."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []
        self._count = 0

    def add(self, shape: tuple[np.ndarray, np.ndarray], pos: Sequence[float] = (0, 0, 0), axis: str = "z") -> None:
        """Append ``shape`` (vertices, faces): its own z axis turned to ``axis``, then moved to ``pos``."""
        verts, faces = shape
        self._verts.append(np.asarray(verts, float) @ AXES[axis].T + np.asarray(pos, float))
        self._faces.append(np.asarray(faces, int) + self._count)
        self._count += len(verts)

    @property
    def verts(self) -> np.ndarray:
        return np.concatenate(self._verts) if self._verts else np.zeros((0, 3))

    @property
    def faces(self) -> np.ndarray:
        return np.concatenate(self._faces) if self._faces else np.zeros((0, 3), int)

    def __bool__(self) -> bool:
        return self._count > 0

    def write(self, path: Path) -> Path:
        v, f = self.verts, self.faces
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        f = f[area > 1e-12]  # the poles of rounded shapes leave slivers
        lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f]
        path.write_text("\n".join(lines) + "\n")
        return path


def _grid_faces(rows: int, cols: int, wrap: bool) -> list[tuple[int, int, int]]:
    """Two triangles per cell of a (rows x cols) vertex grid, counter-clockwise for rows running up and columns
    running counter-clockwise; ``wrap`` joins the last column to the first."""
    faces = []
    for i in range(rows - 1):
        for j in range(cols if wrap else cols - 1):
            a, b = i * cols + j, i * cols + (j + 1) % cols
            c, d = a + cols, b + cols
            faces += [(a, b, d), (a, d, c)]
    return faces


def rounded_box(size: Sequence[float], radius: float, segments: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Box of ``size`` (x, y, z) centred at the origin with every edge and corner rounded to ``radius``.

    A sphere of that radius cut into its eight octants, each moved to one corner of the box; the stretched cells
    between the octants are the flat faces and the fillets. All vertices are shared (smooth shading)."""
    half = np.asarray(size, float) / 2
    r = float(min(radius, half.min() - 1e-6))
    n = max(1, segments)
    lat = np.concatenate([np.linspace(-math.pi / 2, 0.0, n + 1), np.linspace(0.0, math.pi / 2, n + 1)])
    lat_sign = np.concatenate([-np.ones(n + 1), np.ones(n + 1)])
    lon = np.concatenate([np.linspace(k * math.pi / 2, (k + 1) * math.pi / 2, n + 1) for k in range(4)])
    sx = np.concatenate([np.full(n + 1, s) for s in (1, -1, -1, 1)])
    sy = np.concatenate([np.full(n + 1, s) for s in (1, 1, -1, -1)])
    verts = []
    for a, sz in zip(lat, lat_sign, strict=True):
        ring = np.stack(
            [
                r * math.cos(a) * np.cos(lon) + sx * (half[0] - r),
                r * math.cos(a) * np.sin(lon) + sy * (half[1] - r),
                np.full(len(lon), r * math.sin(a) + sz * (half[2] - r)),
            ],
            axis=1,
        )
        verts.append(ring)
    v = np.concatenate(verts)
    cols = len(lon)
    faces = _grid_faces(len(lat), cols, wrap=True)
    # the two poles: each is a ring of four corner points repeated; close it with two triangles
    last = (len(lat) - 1) * cols
    corners = [k * (n + 1) for k in range(4)]
    top = [last + c for c in corners]
    bottom = corners
    faces += [(top[0], top[1], top[2]), (top[0], top[2], top[3])]
    faces += [(bottom[0], bottom[2], bottom[1]), (bottom[0], bottom[3], bottom[2])]
    return v, np.array(faces)


def cylinder(radius: float, length: float, segments: int = 28, chamfer: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Cylinder along its own z, centred at the origin, the two rims cut by ``chamfer``. Smooth wall, flat caps."""
    c = min(chamfer, radius * 0.6, length * 0.3)
    ang = np.linspace(0.0, 2 * math.pi, segments, endpoint=False)
    circle = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    h = length / 2

    def ring(rad: float, z: float) -> np.ndarray:
        return np.concatenate([circle * rad, np.full((segments, 1), z)], axis=1)

    profile = (
        [(radius - c, -h), (radius, -h + c), (radius, h - c), (radius - c, h)] if c > 0 else [(radius, -h), (radius, h)]
    )
    wall = np.concatenate([ring(rad, z) for rad, z in profile])
    faces = _grid_faces(len(profile), segments, wrap=True)
    verts = [wall]
    base = len(wall)
    for z, up in ((h, True), (-h, False)):  # caps with their own vertices: a sharp rim
        verts.append(ring(radius - c, z))
        verts.append(np.array([[0.0, 0.0, z]]))
        centre = base + segments
        for j in range(segments):
            a, b = base + j, base + (j + 1) % segments
            faces.append((centre, a, b) if up else (centre, b, a))
        base += segments + 1
    return np.concatenate(verts), np.array(faces)


def rounded_rectangle(width: float, depth: float, radius: float, segments: int = 6) -> np.ndarray:
    """Counter-clockwise outline (n, 2) of a rectangle centred at the origin with rounded corners."""
    r = min(radius, width / 2 - 1e-6, depth / 2 - 1e-6)
    points = []
    for k, (cx, cy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for a in np.linspace(k * math.pi / 2, (k + 1) * math.pi / 2, segments + 1):
            points.append((cx * (width / 2 - r) + r * math.cos(a), cy * (depth / 2 - r) + r * math.sin(a)))
    return np.array(points)


def plate(outline: np.ndarray, thickness: float, chamfer: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``outline`` (convex, counter-clockwise) extruded from z = 0 to ``thickness``; the top edge cut by ``chamfer``.

    The wall is shared along the outline (rounded corners shade smoothly); wall, chamfer and the two faces each have
    their own vertices, so those edges stay sharp."""
    n = len(outline)
    c = min(chamfer, thickness * 0.5)
    centre = outline.mean(axis=0)
    inner = centre + (outline - centre) * (1 - c / max(1e-9, np.abs(outline - centre).max()))

    def at(poly: np.ndarray, z: float) -> np.ndarray:
        return np.concatenate([poly, np.full((n, 1), z)], axis=1)

    verts = [at(outline, 0.0), at(outline, thickness - c)]
    faces = _grid_faces(2, n, wrap=True)
    base = 2 * n
    if c > 0:
        verts += [at(outline, thickness - c), at(inner, thickness)]
        faces += [tuple(i + base for i in f) for f in _grid_faces(2, n, wrap=True)]
        base += 2 * n
    for poly, z, up in ((inner if c > 0 else outline, thickness, True), (outline, 0.0, False)):
        verts += [at(poly, z), np.array([[*poly.mean(axis=0), z]])]
        mid = base + n
        for j in range(n):
            a, b = base + j, base + (j + 1) % n
            faces.append((mid, a, b) if up else (mid, b, a))
        base += n + 1
    return np.concatenate(verts), np.array(faces)


def prism(outline: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Any simple counter-clockwise ``outline`` extruded along z from ``-length / 2`` to ``length / 2``; all edges
    sharp (every face has its own vertices). For profiles and cut sheet."""
    n = len(outline)
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    low, high = -length / 2, length / 2
    for k in range(n):
        (x0, y0), (x1, y1) = outline[k], outline[(k + 1) % n]
        b = len(verts)
        verts += [(x0, y0, low), (x1, y1, low), (x1, y1, high), (x0, y0, high)]
        faces += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    triangles = triangulate(outline)
    for z, flip in ((high, False), (low, True)):
        b = len(verts)
        verts += [(x, y, z) for x, y in outline]
        faces += [(b + i, b + k, b + j) if flip else (b + i, b + j, b + k) for i, j, k in triangles]
    return np.array(verts), np.array(faces)
