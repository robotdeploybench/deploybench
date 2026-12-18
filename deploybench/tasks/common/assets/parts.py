"""Textured triangle parts shared by workshop backgrounds."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Part:
    """One material's triangles: ``verts`` (n, 3), ``uvs`` (n, 2), ``faces`` (m, 3) index triples."""

    name: str
    verts: list = field(default_factory=list)
    uvs: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    texture: str | None = None  # texture key, if textured
    rgba: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    tile: float = 0.5  # metres per texture repeat

    def _quad(self, p) -> None:
        """Add one planar quad or triangle (3 or 4 points, counter-clockwise seen from outside), planar UVs."""
        p = np.asarray(p, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n) + 1e-12
        a = np.cross(n, [0.0, 0.0, 1.0])
        a = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(a) < 1e-6 else a / np.linalg.norm(a)
        b = np.cross(n, a)
        base = len(self.verts)
        for q in p:
            self.verts.append(q)
            self.uvs.append(((q @ a) / self.tile, (q @ b) / self.tile))
        self.faces += [(base, base + 1, base + 2)] + ([(base, base + 2, base + 3)] if len(p) == 4 else [])

    def box(self, centre, size, rot=(0.0, 0.0, 0.0), bevel: float = 0.0) -> None:
        """Box rotated by Euler angles (x, then y, then z) about its own centre. ``bevel`` cuts every edge and
        corner at 45 degrees by that much, so that edges catch the light instead of ending in a razor line."""
        half = np.asarray(size, float) / 2
        b = min(bevel, 0.45 * float(half.min()))
        r = _rotation(*rot)
        centre = np.asarray(centre, float)

        def corner(signs, full: int) -> np.ndarray:
            """The corner ``signs`` pulled in by the bevel on every axis but ``full``."""
            q = np.array(signs, float) * (half - b)
            q[full] = signs[full] * half[full]
            return q

        def face(points) -> None:
            pts = np.array(points)
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            if n @ pts.mean(axis=0) < 0:  # counter-clockwise as seen from outside
                pts = pts[::-1]
            self._quad(pts @ r.T + centre)

        for a in range(3):  # the six faces
            u, v = (a + 1) % 3, (a + 2) % 3
            for s in (-1, 1):
                ring = []
                for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    signs = [0, 0, 0]
                    signs[a], signs[u], signs[v] = s, su, sv
                    ring.append(corner(signs, a))
                face(ring)
        if b <= 0:
            return
        for d in range(3):  # the twelve edges, each along axis d between the faces of the other two axes
            u, v = (d + 1) % 3, (d + 2) % 3
            for su in (-1, 1):
                for sv in (-1, 1):
                    lo, hi = [0, 0, 0], [0, 0, 0]
                    lo[d], hi[d] = -1, 1
                    lo[u] = hi[u] = su
                    lo[v] = hi[v] = sv
                    face([corner(lo, u), corner(hi, u), corner(hi, v), corner(lo, v)])
        for sx in (-1, 1):  # the eight corners
            for sy in (-1, 1):
                for sz in (-1, 1):
                    face([corner((sx, sy, sz), k) for k in range(3)])

    def cylinder(self, centre, radius, height, n: int = 32, caps: bool = True) -> None:
        """Vertical cylinder (axis +z) with flat side facets."""
        cx, cy, cz = centre
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        for i in range(n):
            a0, a1 = ang[i], ang[(i + 1) % n]
            lo, hi = cz - height / 2, cz + height / 2
            self._quad([(cx + radius * math.cos(a0), cy + radius * math.sin(a0), lo), (cx + radius * math.cos(a1), cy + radius * math.sin(a1), lo),
                        (cx + radius * math.cos(a1), cy + radius * math.sin(a1), hi), (cx + radius * math.cos(a0), cy + radius * math.sin(a0), hi)])  # fmt: skip
            if caps:
                for z, up in ((hi, True), (lo, False)):
                    tri = [
                        (cx, cy, z),
                        (cx + radius * math.cos(a0), cy + radius * math.sin(a0), z),
                        (cx + radius * math.cos(a1), cy + radius * math.sin(a1), z),
                    ]
                    tri = tri if up else tri[::-1]
                    self._quad(tri)

    def ring(self, centre, major: float, minor: float, n: int = 32, m: int = 6) -> None:
        """Torus about the vertical axis (a rolled rib around a drum)."""
        cx, cy, cz = centre
        for i in range(n):
            u0, u1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            for j in range(m):
                v0, v1 = 2 * math.pi * j / m, 2 * math.pi * (j + 1) / m

                def pt(u, v):
                    r = major + minor * math.cos(v)
                    return (cx + r * math.cos(u), cy + r * math.sin(u), cz + minor * math.sin(v))

                self._quad([pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)])

    def scaled(self, k: float) -> Part:
        out = Part(
            self.name,
            [np.asarray(v) * k for v in self.verts],
            list(self.uvs),
            list(self.faces),
            self.texture,
            self.rgba,
            self.tile,
        )
        return out


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


def write_obj(path: Path, part: Part) -> Path:
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in part.verts]
    lines += [f"vt {u:.5f} {v:.5f}" for u, v in part.uvs]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in part.faces if len({a, b, c}) == 3]
    path.write_text("\n".join(lines) + "\n")
    return path
