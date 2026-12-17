"""Drawn shapes of the packing station of ``BoxPacking-v0``: eased edges instead of razor-edged boxes (NumPy only).

The shapes of ``meshkit`` (rounded boxes, chamfered cylinders, plates, prisms) with two things added for this
station: every vertex gets a normal (so a fillet shades as a fillet and a flat face stays flat, whatever the
viewer's smoothing rule), and a shape may carry texture coordinates, either cut from an atlas with one tile per
face of a box (``atlas_uv``: printed artwork) or repeated per metre on the three planes (``tile_uv``: kraft, paint).

Everything here is for looks only (artistic, not measured): whoever uses a :class:`Solid` supplies the collision
shapes and keeps the drawn geom ``contype = conaffinity = 0`` and massless. No vendor or third-party geometry.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from deploybench.models.fixtures import meshkit

Shape = tuple[np.ndarray, np.ndarray, np.ndarray]  # vertices (n, 3), unit normals (n, 3), triangles (m, 3)
UV = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (corner points (m, 3, 3), face normals (m, 3)) -> (m, 3, 2)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def with_normals(shape: tuple[np.ndarray, np.ndarray]) -> Shape:
    """Area-weighted vertex normals of a ``meshkit`` shape: smooth where faces share vertices, sharp elsewhere."""
    v, f = np.asarray(shape[0], float), np.asarray(shape[1], int)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return v, _unit(n), f


def rounded_box(size: Sequence[float], radius: float, segments: int = 3) -> Shape:
    """Box centred at the origin, every edge and corner rounded to ``radius``; exact normals (flat faces stay flat)."""
    half = np.asarray(size, float) / 2
    r = float(min(radius, half.min() - 1e-6))
    v, f = meshkit.rounded_box(size, r, segments)
    core = np.clip(v, -(half - r), half - r)
    return v, _unit(v - core), f


def cylinder(radius: float, length: float, segments: int = 32, chamfer: float = 0.0) -> Shape:
    """Cylinder along its own z with chamfered rims: smooth wall, flat caps."""
    return with_normals(meshkit.cylinder(radius, length, segments, chamfer))


def tube(outer: float, inner: float, length: float, segments: int = 32, chamfer: float = 0.0) -> Shape:
    """Ring along its own z (a roll of tape, a rim): outer wall with chamfered rims, inner wall, two flat annuli."""
    c = min(chamfer, (outer - inner) * 0.4, length * 0.3)
    ang = np.linspace(0.0, 2 * math.pi, segments, endpoint=False)
    circle = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    h = length / 2

    def ring(rad: float, z: float) -> np.ndarray:
        return np.concatenate([circle * rad, np.full((segments, 1), z)], axis=1)

    def band(a: np.ndarray, b: np.ndarray, base: int) -> list[tuple[int, int, int]]:
        faces = []
        for j in range(segments):
            k = (j + 1) % segments
            faces += [(base + j, base + k, base + segments + k), (base + j, base + segments + k, base + segments + j)]
        return faces

    verts: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    # each band has its own vertices: (lower ring, upper ring), counter-clockwise seen from outside
    bands = [
        (ring(outer, -h + c), ring(outer, h - c)),  # outer wall
        (ring(outer - c, -h), ring(outer, -h + c)),  # lower chamfer
        (ring(outer, h - c), ring(outer - c, h)),  # upper chamfer
        (ring(outer - c, h), ring(inner, h)),  # top annulus
        (ring(inner, h), ring(inner, -h)),  # inner wall
        (ring(inner, -h), ring(outer - c, -h)),  # bottom annulus
    ]
    for a, b in bands:
        base = sum(len(x) for x in verts)
        verts += [a, b]
        faces += band(a, b, base)
    return with_normals((np.concatenate(verts), np.array(faces)))


def plate(outline: np.ndarray, thickness: float, chamfer: float = 0.0) -> Shape:
    """Convex counter-clockwise ``outline`` extruded from z = 0 to ``thickness``, the top edge chamfered."""
    return with_normals(meshkit.plate(outline, thickness, chamfer))


def prism(outline: np.ndarray, length: float) -> Shape:
    """Any simple counter-clockwise ``outline`` extruded along z, centred; every edge sharp."""
    return with_normals(meshkit.prism(outline, length))


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


AXIS = {"x": meshkit.AXES["x"], "y": meshkit.AXES["y"], "z": np.eye(3)}  # a shape's own z turned to that axis


def tile_uv(tile: float) -> UV:
    """One texture repeat per ``tile`` metres, projected along the axis each triangle faces most."""

    def uv(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        axis = np.argmax(np.abs(normals), axis=1)
        out = np.zeros(points.shape[:2] + (2,))
        for a, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
            sel = axis == a
            out[sel, :, 0] = points[sel][:, :, i] / tile
            out[sel, :, 1] = points[sel][:, :, j] / tile
        return out

    return uv


def atlas_uv(size: Sequence[float], tiles: dict, centre: Sequence[float] = (0.0, 0.0, 0.0)) -> UV:
    """Box artwork from an atlas. ``tiles[(axis, sign)]`` = ``(rect, up_axis, up_sign)`` for the face of a box of
    ``size`` at ``centre`` whose outward normal is ``sign`` along ``axis``: ``rect`` = (x0, y0, x1, y1) is the
    tile in the image (fractions, y down), the image's up is ``up_sign`` along ``up_axis`` and its right is what a
    viewer in front of the face sees (up x normal). A triangle takes the tile of the face it faces most, so the
    print runs on round the eased edges. A tile given as ``(rect, None, 0)`` is a plain swatch: its centre colour."""
    size_a, centre_a = np.asarray(size, float), np.asarray(centre, float)

    def uv(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        axis = np.argmax(np.abs(normals), axis=1)
        sign = np.where(np.take_along_axis(normals, axis[:, None], axis=1)[:, 0] >= 0, 1, -1)
        out = np.zeros(points.shape[:2] + (2,))
        for (a, s), (rect, up_axis, up_sign) in tiles.items():
            sel = (axis == a) & (sign == s)
            if not sel.any():
                continue
            x0, y0, x1, y1 = rect
            if up_axis is None:
                out[sel] = ((x0 + x1) / 2, 1 - (y0 + y1) / 2)
                continue
            normal, up = np.zeros(3), np.zeros(3)
            normal[a], up[up_axis] = s, up_sign
            right = np.cross(up, normal)
            right_axis = int(np.argmax(np.abs(right)))
            rel = (points[sel] - centre_a) / size_a  # -0.5 .. 0.5 across the box
            col = np.clip(0.5 + right[right_axis] * rel[:, :, right_axis], 0, 1)
            row = np.clip(0.5 - up_sign * rel[:, :, up_axis], 0, 1)
            out[sel, :, 0] = x0 + (x1 - x0) * col
            out[sel, :, 1] = 1 - (y0 + (y1 - y0) * row)
        return out

    return uv


class Solid:
    """Triangles of one drawn part (one material): ``add`` appends a shape, turned and moved; ``write`` saves an OBJ
    with normals, and with texture coordinates when every shape was added with a ``uv``."""

    def __init__(self) -> None:
        self._v: list[np.ndarray] = []
        self._n: list[np.ndarray] = []
        self._f: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._count = 0
        self._textured: bool | None = None

    def add(
        self,
        shape: Shape,
        pos: Sequence[float] = (0, 0, 0),
        rot: np.ndarray | str | None = None,
        uv: UV | None = None,
    ) -> Solid:
        """Append ``shape`` turned by ``rot`` (a matrix, or ``"x"``/``"y"``: the shape's own z onto that axis) and
        moved to ``pos``. ``uv`` reads the final positions and normals."""
        v, n, f = shape
        r = np.eye(3) if rot is None else AXIS[rot] if isinstance(rot, str) else np.asarray(rot, float)
        v = np.asarray(v, float) @ r.T + np.asarray(pos, float)
        n = np.asarray(n, float) @ r.T
        f = np.asarray(f, int)
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        f = f[area > 1e-12]  # the poles of rounded shapes leave slivers
        if self._textured is None:
            self._textured = uv is not None
        if self._textured != (uv is not None):
            raise ValueError("a Solid is textured throughout or not at all")
        if uv is not None:
            self._t.append(uv(v[f], _unit(n[f].sum(axis=1))))
        self._v.append(v)
        self._n.append(n)
        self._f.append(f + self._count)
        self._count += len(v)
        return self

    @property
    def verts(self) -> np.ndarray:
        return np.concatenate(self._v) if self._v else np.zeros((0, 3))

    @property
    def faces(self) -> np.ndarray:
        return np.concatenate(self._f) if self._f else np.zeros((0, 3), int)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        v = self.verts
        return v.min(axis=0), v.max(axis=0)

    def __bool__(self) -> bool:
        return self._count > 0

    def write(self, path: Path) -> Path:
        v, n, f = self.verts, np.concatenate(self._n), self.faces
        lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in n]
        if self._textured:
            t = np.concatenate(self._t).reshape(-1, 2)
            lines += [f"vt {a:.5f} {b:.5f}" for a, b in t]
            for k, (a, b, c) in enumerate(f + 1):
                lines.append(f"f {a}/{3 * k + 1}/{a} {b}/{3 * k + 2}/{b} {c}/{3 * k + 3}/{c}")
        else:
            lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f + 1]
        path.write_text("\n".join(lines) + "\n")
        return path


VISUAL = 'contype="0" conaffinity="0" density="0" group="1"'  # a drawn geom: collides with nothing, weighs nothing


class Drawn:
    """The drawn layer of one fixture: writes each mesh once (``<key>.obj`` in the asset directory) and collects
    the ``<mesh>`` lines and the visual-only ``<geom>`` lines that use them.

    Geom names read ``<thing>-<part>``: all parts of one thing (a tape gun, one tote, a rack) share the prefix, so
    a test can ask that no two different things run through each other."""

    def __init__(self, asset_dir: Path) -> None:
        self.dir = asset_dir
        self.assets: list[str] = []
        self.geoms: list[str] = []
        self._keys: set[str] = set()

    def mesh(self, key: str, solid: Solid) -> str:
        if key in self._keys:
            raise ValueError(f"mesh {key!r} written twice")
        self._keys.add(key)
        solid.write(self.dir / f"{key}.obj")
        self.assets.append(f'<mesh name="{key}" file="{key}.obj" inertia="shell"/>')
        return key

    def geom(self, name: str, mesh: str, material: str, pos: Sequence[float] = (0, 0, 0), yaw: float = 0.0) -> None:
        """A drawn geom of ``mesh`` (already written), moved to ``pos`` and turned by ``yaw`` about z."""
        at = " ".join(f"{v:.4f}" for v in pos)
        quat = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
        self.geoms.append(
            f'<geom name="{name}" type="mesh" mesh="{mesh}" pos="{at}" quat="{quat}" material="{material}" {VISUAL}/>'
        )

    def part(self, name: str, solid: Solid, material: str) -> None:
        """A drawn geom with its own mesh, its vertices already in the fixture's frame."""
        self.geom(name, self.mesh(name.replace("-", "_"), solid), material)

    def raw(self, line: str) -> None:
        """Any other visual-only geom line."""
        self.geoms.append(line)
