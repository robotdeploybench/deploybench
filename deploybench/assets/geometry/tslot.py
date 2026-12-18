"""T-slot aluminium extrusions drawn by code, in any length.

A profile is a rectangle of 40 mm modules (4040, 40120, ...) with, by default, one T-slot per
module on every face. The dimensions are typical of 40 series profiles with an 8 mm slot, rounded
and written here; no vendor or third-party CAD geometry is used. Meshes are for looks only: whoever uses them
supplies the collision shapes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

MODULE = 0.040  # m
# one slot, in (offset along the face, depth into the profile), from one lip to the other
_SLOT = (
    (-0.0041, 0.0000),
    (-0.0041, 0.0045),
    (-0.0103, 0.0045),
    (-0.0103, 0.0070),
    (-0.0045, 0.0128),
    (0.0045, 0.0128),
    (0.0103, 0.0070),
    (0.0103, 0.0045),
    (0.0041, 0.0045),
    (0.0041, 0.0000),
)
CHAMFER = 0.0012  # m, on the four outer edges
BORE_RADIUS = 0.0034  # m, centre hole of each module, shown on the cut ends


def outline(width: float, height: float, wide_slots: int | None = None) -> np.ndarray:
    """Counter-clockwise cross-section (n, 2) centred at the origin.

    Each side gets ``round(side / 40 mm)`` slots, spread evenly; ``wide_slots`` sets another
    number on the two faces along ``width``.
    """
    if min(width, height) < MODULE - 1e-9:
        raise ValueError("a T-slot profile is at least one 40 mm module wide and high")
    points: list[np.ndarray] = []
    half = np.array([width / 2, height / 2])
    # faces in counter-clockwise order: (start corner, direction along the face, inward normal)
    faces = (
        ((-1, -1), (1, 0), (0, 1)),
        ((1, -1), (0, 1), (-1, 0)),
        ((1, 1), (-1, 0), (0, -1)),
        ((-1, 1), (0, -1), (1, 0)),
    )
    for corner, along, inward in faces:
        start, along, inward = half * corner, np.array(along, float), np.array(inward, float)
        length = width if along[0] else height
        count = wide_slots if wide_slots is not None and along[0] else max(1, round(length / MODULE))
        points.append(start + along * CHAMFER)
        for k in range(count):
            centre = length * (k + 0.5) / count
            points.extend(start + along * (centre + u) + inward * v for u, v in _SLOT)
        points.append(start + along * (length - CHAMFER))
    return np.array(points)


def bores(width: float, height: float, wide_slots: int | None = None) -> list[tuple[float, float]]:
    """Centres of the bores in the cross-section, one under each slot position of :func:`outline`."""
    nx = wide_slots if wide_slots is not None else max(1, round(width / MODULE))
    ny = max(1, round(height / MODULE))
    return [(width * ((i + 0.5) / nx - 0.5), height * ((j + 0.5) / ny - 0.5)) for i in range(nx) for j in range(ny)]


def triangulate(polygon: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a simple counter-clockwise polygon."""

    def cross(a, b, c) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    left = list(range(len(polygon)))
    triangles = []
    while len(left) > 3:
        for k, j in enumerate(left):
            i, m = left[k - 1], left[(k + 1) % len(left)]
            a, b, c = polygon[i], polygon[j], polygon[m]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(
                min(cross(a, b, p), cross(b, c, p), cross(c, a, p)) >= -1e-12
                for p in (polygon[n] for n in left if n not in (i, j, m))
            ):
                continue
            triangles.append((i, j, m))
            left.pop(k)
            break
        else:
            raise ValueError("the polygon is not simple and counter-clockwise")
    triangles.append(tuple(left))
    return triangles


def write_prism(path: Path, polygon: np.ndarray, length: float) -> None:
    """OBJ of ``polygon`` extruded along +z from -length/2 to +length/2, with flat faces."""
    n = len(polygon)
    lines: list[str] = []
    faces: list[str] = []
    count = 0

    def vertex(x: float, y: float, z: float) -> int:
        nonlocal count
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
        count += 1
        return count

    low, high = -length / 2, length / 2
    for k in range(n):  # sides, each with its own vertices so that edges stay sharp
        (x0, y0), (x1, y1) = polygon[k], polygon[(k + 1) % n]
        a, b, c, d = vertex(x0, y0, low), vertex(x1, y1, low), vertex(x1, y1, high), vertex(x0, y0, high)
        faces += [f"f {a} {b} {c}", f"f {a} {c} {d}"]
    triangles = triangulate(polygon)
    for z, flip in ((high, False), (low, True)):
        ids = [vertex(x, y, z) for x, y in polygon]
        for i, j, k in triangles:
            faces.append(f"f {ids[i]} {ids[k] if flip else ids[j]} {ids[j] if flip else ids[k]}")
    path.write_text("\n".join(lines + faces) + "\n")


# quaternions that turn a prism's own z axis (its length) into a fixture's x, y or z
ALONG = {"x": "0.5 0.5 0.5 0.5", "y": "0.7071068 -0.7071068 0 0", "z": "1 0 0 0"}
SOLID_ATTRS = 'group="3" rgba="0.5 0.5 0.5 1"'  # collision geoms: hidden group, flat grey
LOOK_ATTRS = 'contype="0" conaffinity="0" group="1" density="0"'  # visual geoms: no collision, no mass


def beam(
    name: str,
    axis: str,
    length: float,
    across: tuple[float, float],
    pos: tuple[float, float, float],
    *,
    mesh: Callable[[str, np.ndarray, float], str],
    mesh_key: str,
    material: str,
    collide: bool = True,
    solid_attrs: str = SOLID_ATTRS,
    look_attrs: str = LOOK_ATTRS,
) -> list[str]:
    """MJCF geoms of one profile along ``axis`` with cross-section ``across`` (prism x, y).

    A box carries the collision (``name``) and a mesh of the profile the look (``name_vis``).
    ``mesh(key, polygon, length)`` registers and returns the mesh asset; the two attribute strings
    are copied verbatim into the geoms, so a fixture keeps its exported bytes.
    """
    sx, sy = across
    # box size in the fixture frame: where ALONG sends the prism's x, y and length
    size = {"x": (length, sx, sy), "y": (sx, length, sy), "z": (sx, sy, length)}[axis]
    at = " ".join(f"{v:.4f}" for v in pos)
    geoms = []
    if collide:
        geoms.append(
            f'<geom name="{name}" type="box" size="{" ".join(f"{v / 2:.4f}" for v in size)}" pos="{at}" {solid_attrs}/>'
        )
    key = mesh(mesh_key, outline(sx, sy), length)
    geoms.append(
        f'<geom name="{name}_vis" type="mesh" mesh="{key}" pos="{at}" quat="{ALONG[axis]}" '
        f'material="{material}" {look_attrs}/>'
    )
    return geoms
