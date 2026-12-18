"""Drawn layer of the camshaft cell: meshes per material over hidden collision shapes (NumPy only).

The conveyor, the racks and the hall of ``CamshaftTending-v0`` were stacked boxes with razor edges. Here their look
is a separate layer, as in ``box_folding_jig``: what collides stays a few plain primitives in the hidden geom group
3, and what is seen is one mesh per material made of eased shapes (``meshkit``: rounded boxes, chamfered cylinders,
plates, prisms) plus the shapes this cell needs (bent sheet, rolled sections, V blocks). Visual only: the mesh geoms
have ``contype = conaffinity = 0`` and no mass.

Meshes of a textured material carry texture coordinates by box projection at a fixed scale in metres (each face
takes the two axes it lies along), so a paint or steel map has the same grain on a 5 cm tube and on a 2 m panel.
The coordinates are written per face corner; the vertices stay shared, so rounded edges still shade smoothly.

Appearance is artistic, not measured; no third-party geometry, no pixels from footage, no text, logo or brand.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures.surfaces import noise

LOOK_ATTRS = 'contype="0" conaffinity="0" group="1" density="0"'  # drawn geoms: no collision, no mass
HIDDEN_GROUP = 3  # collision primitives under a drawn layer

Shape = tuple[np.ndarray, np.ndarray]


def rot(axis: str, degrees: float) -> np.ndarray:
    """Rotation matrix about a coordinate axis (right-handed, as MJCF's ``euler`` about one axis)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return {
        "x": np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        "y": np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        "z": np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
    }[axis]


class Look:
    """Drawn shapes of one body, collected per material; ``write`` saves one OBJ per material.

    ``materials`` maps a material name to the size in metres of one repeat of its texture, or to ``None`` for a
    plain colour (no texture coordinates are written then).
    """

    def __init__(self, prefix: str, materials: dict[str, float | None]) -> None:
        self.prefix = prefix
        self.materials = materials
        self._verts: dict[str, list[np.ndarray]] = {name: [] for name in materials}
        self._faces: dict[str, list[np.ndarray]] = {name: [] for name in materials}
        self._count = dict.fromkeys(materials, 0)

    def add(
        self,
        material: str,
        shape: Shape,
        pos: Sequence[float] = (0, 0, 0),
        axis: str = "z",
        turn: np.ndarray | None = None,
    ) -> np.ndarray:
        """Append ``shape``: its own z axis turned to ``axis``, then turned by the matrix ``turn``, then moved.
        Returns the vertices as placed."""
        verts, faces = shape
        v = np.asarray(verts, float) @ meshkit.AXES[axis].T
        if turn is not None:
            v = v @ np.asarray(turn, float).T
        v = v + np.asarray(pos, float)
        self._verts[material].append(v)
        self._faces[material].append(np.asarray(faces, int) + self._count[material])
        self._count[material] += len(v)
        return v

    def box(
        self,
        material: str,
        half: Sequence[float],
        pos: Sequence[float],
        radius: float = 0.002,
        turn: np.ndarray | None = None,
        segments: int = 2,
    ) -> np.ndarray:
        """A box of half sizes ``half`` with every edge rounded to ``radius`` (at most a third of its thinnest side)."""
        r = min(radius, 2 * min(half) / 3)
        return self.add(material, flat_faced(meshkit.rounded_box([2 * h for h in half], r, segments)), pos, turn=turn)

    def cylinder(
        self,
        material: str,
        radius: float,
        length: float,
        pos: Sequence[float],
        axis: str = "z",
        chamfer: float = 0.0,
        segments: int = 20,
        turn: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.add(material, meshkit.cylinder(radius, length, segments, chamfer), pos, axis, turn)

    def vertices(self, material: str) -> np.ndarray:
        return np.concatenate(self._verts[material]) if self._verts[material] else np.zeros((0, 3))

    def write(self, directory: Path) -> tuple[list[str], list[str]]:
        """Write the OBJ files; return the ``<mesh>`` assets and the drawn geoms (in the order of ``materials``)."""
        assets, geoms = [], []
        for material, tile in self.materials.items():
            if not self._verts[material]:
                continue
            key = f"{self.prefix}_{material}"
            write_obj(directory / f"{key}.obj", self.vertices(material), np.concatenate(self._faces[material]), tile)
            assets.append(f'<mesh name="{key}" file="{key}.obj"/>')
            geoms.append(f'<geom name="{key}_vis" type="mesh" mesh="{key}" material="{material}" {LOOK_ATTRS}/>')
        return assets, geoms


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, tile: float | None) -> Path:
    """Save an OBJ without normals (MuJoCo shades smoothly across shared vertices). With ``tile``, every face
    corner gets a texture coordinate by box projection: the two axes the face lies along, in units of ``tile``."""
    cross = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    keep = np.linalg.norm(cross, axis=1) > 1e-12  # the poles of rounded shapes leave slivers
    faces, cross = faces[keep], cross[keep]
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts]
    if tile is None:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    else:
        major = np.abs(cross).argmax(axis=1)
        others = np.array([[1, 2], [0, 2], [0, 1]])[major]  # (faces, 2): the axes each face lies along
        corners = verts[faces]  # (faces, 3, 3)
        uv = np.take_along_axis(corners, others[:, None, :].repeat(3, axis=1), axis=2) / tile
        uv = np.round(uv.reshape(-1, 2), 4)
        unique, index = np.unique(uv, axis=0, return_inverse=True)
        index = index.reshape(-1, 3) + 1
        lines += [f"vt {u:.4f} {v:.4f}" for u, v in unique]
        lines += [
            f"f {a + 1}/{ta} {b + 1}/{tb} {c + 1}/{tc}" for (a, b, c), (ta, tb, tc) in zip(faces, index, strict=True)
        ]
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- shapes


def flat_faced(shape: Shape) -> Shape:
    """``shape`` (an axis-aligned rounded box) with the vertices of its six flat faces split from the fillets.

    A rounded box that shares all its vertices shades its flat faces with the fillets' normals at the corners,
    which shows as a diagonal sheen across a large panel. With their own vertices the faces are flat and the
    fillets still shade smoothly."""
    verts, faces = np.asarray(shape[0], float), np.asarray(shape[1], int)
    normal = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-12
    faces, normal = faces[keep], normal[keep] / length[keep, None]
    major = np.abs(normal).argmax(axis=1)
    flat = np.abs(normal[np.arange(len(faces)), major]) > 0.9999
    side = np.where(flat, 2 * major + (normal[np.arange(len(faces)), major] > 0), -1)
    out_verts = [verts]
    out_faces = faces.copy()
    count = len(verts)
    for s in range(6):
        rows = np.flatnonzero(side == s)
        if not len(rows):
            continue
        used, inverse = np.unique(faces[rows], return_inverse=True)
        out_verts.append(verts[used])
        out_faces[rows] = count + inverse.reshape(-1, 3)
        count += len(used)
    return np.concatenate(out_verts), out_faces


def arc(centre: Sequence[float], radius: float, start_deg: float, end_deg: float, n: int = 5) -> list[tuple]:
    """Points of a circular arc in the plane, ends included."""
    return [
        (centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a))
        for a in np.radians(np.linspace(start_deg, end_deg, n + 1))
    ]


def strip_outline(centreline: Sequence[Sequence[float]], thickness: float) -> np.ndarray:
    """Counter-clockwise outline of a sheet of ``thickness`` whose middle follows the open polyline ``centreline``
    (mitred corners): the section of folded sheet metal, to be extruded with ``meshkit.prism``."""
    p = np.asarray(centreline, float)
    seg = np.diff(p, axis=0)
    seg /= np.linalg.norm(seg, axis=1, keepdims=True)
    normal = np.stack([-seg[:, 1], seg[:, 0]], axis=1)
    left = []
    for i in range(len(p)):
        if i == 0:
            n = normal[0]
        elif i == len(p) - 1:
            n = normal[-1]
        else:
            n = normal[i - 1] + normal[i]
            n = n / np.linalg.norm(n) / max(0.5, float(np.dot(n / np.linalg.norm(n), normal[i])))
        left.append(n * thickness / 2)
    left = np.asarray(left)
    outline = np.concatenate([p - left, (p + left)[::-1]])
    x, y = outline[:, 0], outline[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return outline if area > 0 else outline[::-1]


def i_section(depth: float, width: float, web: float, flange: float, fillet: float, n: int = 3) -> np.ndarray:
    """Counter-clockwise outline of a rolled I (H) section: the web along x (``depth``), the flanges along y
    (``width``), with the fillets between web and flanges."""
    hd, hw, tw, tf, r = depth / 2, width / 2, web / 2, flange, fillet
    # one quadrant (+x, +y): the flange's outer corner, its tip, its inner face, the fillet down to the web
    quadrant = [(hd, hw), (hd - tf, hw), *arc((hd - tf - r, tw + r), r, 0.0, -90.0, n)]
    pts: list[tuple[float, float]] = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        q = [(sx * x, sy * y) for x, y in quadrant]
        pts += q if sx * sy > 0 else q[::-1]
    return _ccw(np.asarray(pts))


def _ccw(outline: np.ndarray) -> np.ndarray:
    x, y = outline[:, 0], outline[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return outline if area > 0 else outline[::-1]


def vee_outline(plate: float, thick: float, groove: float, tip: float = 0.002) -> np.ndarray:
    """Counter-clockwise outline (x, z) of a moulded V block standing on z = 0: two arms at 45 degrees of length
    ``plate`` and thickness ``thick`` whose inner faces meet on the groove line at height ``groove``; the arms'
    tips are cut by ``tip``. The solid of ``cradle.vblock``'s two plates above z = 0."""
    s = math.sqrt(0.5)
    top_in = (s * plate, groove + s * plate)
    top_out = (s * plate + s * thick, groove + s * plate - s * thick)
    foot = max(2 * s * thick - groove, 0.001)  # where the arm's outer face meets z = 0
    right = [
        (foot, 0.0),
        (top_out[0] - s * tip, top_out[1] - s * tip),
        (top_out[0] - s * tip, top_out[1] + s * tip),
        (top_in[0] + s * tip, top_in[1] + s * tip),
        (top_in[0] - s * tip, top_in[1] - s * tip),
    ]
    left = [(-x, z) for x, z in reversed(right)]
    return _ccw(np.asarray([*right, (0.0, groove), *left]))


def hex_head(across: float, height: float) -> Shape:
    """A hexagon bolt head or nut (``across`` flats), along its own z, centred."""
    return meshkit.cylinder(across / math.sqrt(3.0), height, 6, min(0.0006, height / 4))


# --------------------------------------------------------------------------- painted maps (artistic, fixed seeds)


def satin(seed: int, size: int, colour: tuple[float, float, float], mottle: float = 0.03) -> np.ndarray:
    """Even satin paint or moulded plastic for a repeating map: a faint orange peel and soft clouds, no borders
    (painted dirt gathers at the square's edges, which would draw a grid on a repeated map)."""
    rng = np.random.default_rng(seed)
    s = (size, size)
    img = np.ones((size, size, 3)) * np.array(colour)
    img *= (1 + mottle * (0.6 * _periodic(rng, s, 4) + 0.4 * _periodic(rng, s, 40)))[..., None]
    return np.clip(img, 0.0, 1.0)


def brushed_steel(seed: int, size: int, colour: tuple[float, float, float], streak: float = 0.04) -> np.ndarray:
    """Brushed stainless sheet for a repeating map: a fine grain along the image rows, soft clouds, no stains."""
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 1.0, (size, 1)) * np.ones((1, size))
    grain = 0.6 * grain + 0.4 * np.roll(grain, 1, axis=0)
    fine = rng.normal(0.0, 1.0, (size, size))
    fine = (fine + np.roll(fine, 1, axis=1) + np.roll(fine, 2, axis=1) + np.roll(fine, 3, axis=1)) / 2.0
    tone = 1 + streak * (0.5 * grain + 0.35 * fine) + 0.02 * _periodic(rng, (size, size), 3)
    return np.clip(np.ones((size, size, 3)) * np.array(colour) * tone[..., None], 0.0, 1.0)


def _periodic(rng: np.random.Generator, shape: tuple[int, int], cells: int) -> np.ndarray:
    """Value noise in [-1, 1] that repeats at the borders of the image."""
    base = noise(rng, (shape[0] * 2, shape[1] * 2), (cells * 2, cells * 2))
    h, w = shape
    wy = np.linspace(0.0, 1.0, h, endpoint=False)[:, None]
    wx = np.linspace(0.0, 1.0, w, endpoint=False)[None, :]
    a, b, c, d = base[:h, :w], base[:h, w:], base[h:, :w], base[h:, w:]
    # cross-fade the four quadrants so that opposite borders meet
    out = a * wy * wx + b * wy * (1 - wx) + c * (1 - wy) * wx + d * (1 - wy) * (1 - wx)
    return out / max(1e-9, float(np.abs(out).max()))
