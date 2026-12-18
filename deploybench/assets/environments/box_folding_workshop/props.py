"""Visual-only workshop background for the ALOHA-style box-folding cell, built from primitives by code.

What the workshop behind the bench holds, drawn generically (artistic, not measured; no brand, text or
logo): a stack of three ribbed steel drums, a black structural column and a
steel rack with a thick maple worktop on top, sealed kraft cartons on its lower shelf and a few tools on
top.  The layout and proportions follow a VIGA reconstruction trial (gpt-6-luna, 6 rounds; its Blender script
was only a layout reference) and are re-implemented here in NumPy: no Blender at build or run time.

Frame: metres, origin on the floor under the middle of the rack, ``+x`` to the right as seen from the
front camera, ``+y`` away from it, ``+z`` up.  ``workshop_parts(scale)`` returns :class:`Part` objects
(one triangle mesh per material); ``write_workshop_props(directory)`` writes one OBJ per part plus the
textures and returns the list of specs (``name``, ``obj``, ``texture`` or ``rgba``) for MJCF assets.
All faces are flat (own vertices per face) so edges stay sharp; UVs are planar, one texture repeat per
``tile`` metres of the face.  Use the meshes as ``contype=0 conaffinity=0 density=0`` visual geoms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deploybench.assets.materials import aloha_surfaces


@dataclass
class Part:
    """One material's triangles: ``verts`` (n, 3), ``uvs`` (n, 2), ``faces`` (m, 3) index triples."""

    name: str
    verts: list = field(default_factory=list)
    uvs: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    texture: str | None = None  # key of ``aloha_surfaces.write_aloha_textures`` or None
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


def _closed_carton(part: Part, tape: Part, centre, size, yaw: float = 0.0) -> None:
    """Closed carton with eased edges and a strip of tape over the seam of its top flaps and down both ends."""
    cx, cy, cz = centre
    w, d, h = size
    part.box(centre, size, rot=(0, 0, yaw), bevel=0.004)
    part_tape = min(0.048, d * 0.35)
    c, s_ = math.cos(yaw), math.sin(yaw)
    tape.box((cx, cy, cz + h / 2 + 0.0006), (w + 0.002, part_tape, 0.0012), rot=(0, 0, yaw))
    for e in (-1, 1):
        at = (cx + e * (w / 2 + 0.0006) * c, cy + e * (w / 2 + 0.0006) * s_, cz + h / 2 - 0.03)
        tape.box(at, (0.0012, part_tape, 0.06), rot=(0, 0, yaw))


def _tote(part: Part, centre, size) -> None:
    """Plastic storage bin: a body with eased edges, a wider rim around its open top and a dark inside."""
    cx, cy, cz = centre
    w, d, h = size
    part.box((cx, cy, cz - 0.004), (w, d, h - 0.008), bevel=0.006)
    part.box((cx, cy, cz + h / 2 - 0.006), (w + 0.012, d + 0.012, 0.012), bevel=0.004)
    part.box((cx, cy - d / 2 - 0.004, cz - h * 0.05), (w * 0.34, 0.006, h * 0.3), bevel=0.002)  # label holder


def _drum(part: Part, cx: float, cy: float, z: float, radius: float = 0.38, height: float = 0.78) -> None:
    """Steel drum centred at height ``z``: body, two rolled ribs, chime rings at both ends and a recessed lid."""
    part.cylinder((cx, cy, z), radius, height, 40)
    for dz in (-0.32, 0.32):
        part.ring((cx, cy, z + dz * height), radius - 0.007, 0.03 * radius / 0.38, n=40, m=6)
    for end in (-1, 1):
        part.ring((cx, cy, z + end * height / 2), radius, 0.012 * radius / 0.38, n=40, m=6)
    part.cylinder((cx, cy, z + height / 2 - 0.012), radius * 0.2, 0.03, 14)  # bung


def workshop_parts(scale: float = 1.0) -> list[Part]:
    """The workshop props, one :class:`Part` per material (``scale`` multiplies every length)."""
    steel = Part("steel", texture="painted_steel", rgba=(0.42, 0.43, 0.43, 1), tile=0.6)
    drum = Part("drums", rgba=(0.42, 0.40, 0.35, 1))  # warm grey-brown, as the drums in the footage read
    dark = Part("dark_iron", rgba=(0.12, 0.13, 0.12, 1))
    wood = Part("maple_top", texture="maple", rgba=(0.85, 0.66, 0.40, 1), tile=1.8)
    kraft = Part("cartons", texture="kraft_outer", rgba=(0.72, 0.56, 0.36, 1), tile=0.5)
    tape = Part("carton_tape", rgba=(0.60, 0.45, 0.28, 1))
    red = Part("tool_red", rgba=(0.65, 0.04, 0.04, 1))
    black = Part("tool_black", rgba=(0.04, 0.04, 0.04, 1))
    yellow = Part("tool_yellow", rgba=(0.80, 0.58, 0.04, 1))

    dark.box((-1.32, 0.62, 1.55), (0.12, 0.34, 3.1), bevel=0.01)  # structural column behind the drums
    for x in (-0.18, 1.85):  # rack uprights with perforation rails
        steel.box((x, 0.08, 1.48), (0.11, 0.16, 2.96), bevel=0.008)
        for z in (0.18, 1.02, 2.48, 2.92):
            dark.box((x, 0.0, z), (0.13, 0.09, 0.035), bevel=0.004)
        for k in range(18):  # a row of slots on the upright's face, as on boltless shelving
            dark.box((x, -0.0005, 0.35 + k * 0.14), (0.022, 0.003, 0.05), bevel=0.001)
    for z in (0.23, 1.06, 2.51):  # beams (the middle ones flush with the lower shelf)
        steel.box((0.835, -0.015, z), (2.08, 0.14, 0.12), bevel=0.008)
        steel.box((0.835, 0.22, z), (2.08, 0.12, 0.12), bevel=0.008)
    steel.box((0.835, 0.11, 1.06), (2.04, 0.68, 0.12), bevel=0.006)  # lower steel shelf
    wood.box((0.835, 0.10, 2.56), (2.12, 0.78, 0.11), bevel=0.012)  # thick maple worktop
    for i in range(3):  # three stacked ribbed drums
        _drum(drum, -1.67, 0.03, 0.49 + i * 0.82)
    _closed_carton(kraft, tape, (0.37, 0.12, 1.36), (0.64, 0.48, 0.48))
    _closed_carton(kraft, tape, (1.34, 0.14, 1.34), (0.57, 0.45, 0.44))
    yellow.box((0.38, 0.02, 2.675), (0.36, 0.26, 0.12), bevel=0.012)  # tools on the worktop
    yellow.box((0.38, 0.02, 2.745), (0.20, 0.04, 0.03), bevel=0.008)  # the case's handle
    dark.box((1.12, 0.04, 2.66), (0.42, 0.10, 0.09), bevel=0.01)
    red.box((1.60, 0.03, 2.67), (0.22, 0.12, 0.11), bevel=0.012)
    black.cylinder((0.88, 0.02, 2.785), 0.035, 0.34, 20)
    parts = [steel, drum, dark, wood, kraft, tape, red, black, yellow]
    return [p.scaled(scale) if scale != 1.0 else p for p in parts]


def write_obj(path: Path, part: Part) -> Path:
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in part.verts]
    lines += [f"vt {u:.5f} {v:.5f}" for u, v in part.uvs]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in part.faces if len({a, b, c}) == 3]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_workshop_props(directory: Path, scale: float = 1.0) -> list[dict]:
    """Write ``aloha_<part>.obj`` for each part and the textures; return ``[{name, obj, texture, rgba}]``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    textures = aloha_surfaces.write_aloha_textures(directory)
    specs = []
    for part in workshop_parts(scale):
        obj = write_obj(directory / f"aloha_{part.name}.obj", part)
        specs.append({"name": part.name, "obj": obj, "texture": textures.get(part.texture), "rgba": part.rgba})
    return specs
