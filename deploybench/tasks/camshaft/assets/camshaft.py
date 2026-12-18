"""Procedural engine camshaft: visual meshes plus a light collision model of cylinders.

A camshaft of an in-line four (one shaft per bank: five journals, eight lobes in pairs between
them, a stepped end collar). Every pool part gets its own instance (end stubs, lobe phasing,
journal radius jitter, mass), so the line does not look cloned. All dimensions are assumptions
read off the proportions of an operation video (no metric scale there; see
``deploybench.tasks.camshaft.params``); the geometry is typical of passenger-car shafts and is
written here. No third-party CAD is used.

Frame: the body origin is the shaft centre, the axis is local +x (the collar end is at +x).
Journals and lobes sit at fixed axial positions (the same on every part), so a grasp or a
support at a journal needs no per-part lookup; only the end stubs and the radii vary.

Collision (contype 2, conaffinity 1: parts never collide with one another, only with the
fixtures and the robot, which keeps the contact count low) is a cylinder for the core that spans the
drawn shaft from end face to end face (a part stands on its end in the rack), a cylinder per journal, a cylinder per lobe (the mean of the cam's base circle and nose radius, so a
lobe's nose reaches up to ``LOBE_NOSE - LOBE_COLLISION_R`` m beyond its collision shape) and a
cylinder for the collar. Inertia is that of a solid cylinder of the lobe radius with the stated
mass.

Look (artistic, not measured; the collision shapes and the inertia above do not depend on it): each
cam is a tangent cam (base circle, nose circle, two straight flanks) with chamfered rims; the two cams
of a cylinder point the same way and the cylinders follow each other by quarter turns in firing order
1-3-4-2. Journals and collar have chamfered rims and a fillet at the root, both end faces a centre
hole, and the collar end a turned-down drive nose with a key. The core is dark as cast; journals, cam
flanks and nose are ground or turned steel. About 6600 vertices per part number, shared by its parts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import parameter_key, resolve_model
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.surfaces import noise as _noise

# axial layout (m), shared by every part
JOURNAL_PITCH = 0.084  # between neighbouring journals; five journals centred on the shaft centre
N_JOURNALS = 5
N_LOBES = 8
CENTRE_JOURNAL_HALF = 0.021  # the middle journal is a wide land: it is where a gripper takes the part
JOURNAL_HALF = 0.010
LOBE_HALF = 0.006
# lobe centres within each of the four intervals between journals, as fractions of the interval: the pairs
# sit away from the middle journal, leaving a free span of ~80 mm around it for the gripper
LOBE_FRACTIONS = ((0.30, 0.55), (0.20, 0.45), (0.55, 0.80), (0.45, 0.70))
LOBE_BASE = 0.0165  # base circle radius
LOBE_NOSE = 0.0225  # radius at the nose
LOBE_COLLISION_R = 0.0200
CORE_R = 0.0115
COLLAR_R = 0.0185
COLLAR_HALF = 0.006
COLLAR_FROM_END = 0.022  # collar centre to the +x end face
N_PHI = 28  # facets around the core (drawn)
N_CAM = 40  # points around a cam (drawn)
LOBE_NOSE_R = 0.0060  # radius of a cam's nose circle (drawn only)
DESIGN = "camshaft-6"


@dataclass(frozen=True)
class CamshaftShape:
    tail_neg: float  # m: end stub beyond the last journal on the -x side
    tail_pos: float  # m: same on the +x side (carries the collar)
    journal_r: float  # m
    phase_seed: int

    @property
    def length(self) -> float:
        return 2 * 2 * JOURNAL_PITCH + self.tail_neg + self.tail_pos


def journal_x() -> list[float]:
    return [(i - 2) * JOURNAL_PITCH for i in range(N_JOURNALS)]


def lobe_x() -> list[float]:
    xs = journal_x()
    return [xs[i] + f * JOURNAL_PITCH for i in range(N_JOURNALS - 1) for f in LOBE_FRACTIONS[i]]


def sample_shapes(
    n: int, seed: int, tail_neg: tuple[float, float], tail_pos: tuple[float, float], journal_r: tuple[float, float]
) -> list[CamshaftShape]:
    rng = np.random.default_rng(seed)
    return [
        CamshaftShape(
            tail_neg=float(rng.uniform(*tail_neg)),
            tail_pos=float(rng.uniform(*tail_pos)),
            journal_r=float(rng.uniform(*journal_r)),
            phase_seed=int(rng.integers(0, 2**31 - 1)),
        )
        for _ in range(n)
    ]


def camshaft_parameters(shape: CamshaftShape, mass: float, friction: float) -> dict:
    return {"shape": asdict(shape), "mass": mass, "friction": friction, "design": DESIGN}


# --------------------------------------------------------------------------- meshes and painted maps
#
# Drawn layer only (artistic, not measured; no third-party geometry): the collision cylinders and the inertia
# further down do not read anything in this section.

TEX_W, TEX_H = 160, 2048  # core map: columns around the axis, rows along it
END_MAP = 0.05  # fraction of the rows reserved for end faces
CHAMFER = 0.0010  # m: edge break of journals, collar and cams
NOSE_R = 0.0095  # m: the drive nose beyond the collar is turned down to this radius
NOSE_LEN = 0.0120  # m
KEY = (0.0090, 0.0040, 0.0020)  # m: length, width and height above the nose of the drive key
CENTRE_HOLE = (0.0034, 0.0045)  # m: mouth radius and depth of the centre hole in each end face
CAM_ORDER = (0.0, 1.5 * math.pi, 0.5 * math.pi, math.pi)  # cam angle of cylinders 1 to 4 (firing order 1-3-4-2)


def _axial_v(x: float, x0: float, x1: float) -> float:
    return END_MAP + (1 - END_MAP) * (x - x0) / (x1 - x0)


def _revolve(
    polylines: list[list[tuple[float, float]]], x0: float, x1: float, n_phi: int = N_PHI
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface of revolution about x of consecutive polylines of (x, r), with texture coordinates.

    Each polyline has its own vertices: shading is smooth along a polyline and sharp where one ends and the next
    begins (a chamfer keeps its edges). u runs once around (the seam column is duplicated), v along the axis from
    ``x0`` to ``x1``. The first 5% of the map is reserved for radial turning marks on the ends.
    Returns vertices, faces and (u, v).
    """
    phi = np.linspace(0, 2 * math.pi, n_phi + 1)
    cols = n_phi + 1
    verts: list[tuple[float, float, float]] = []
    uv: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []

    for index, prof in enumerate(polylines):
        end_face = index < 2 or index >= len(polylines) - 2
        base = len(verts)
        for x, r in prof:
            verts += [(x, r * math.cos(p), r * math.sin(p)) for p in phi]
            v = r * END_MAP / CORE_R if end_face else _axial_v(x, x0, x1)
            uv += [(j / n_phi, v) for j in range(cols)]
        for i in range(len(prof) - 1):
            for j in range(n_phi):
                a, b = base + i * cols + j, base + i * cols + j + 1
                c, d = base + (i + 1) * cols + j + 1, base + (i + 1) * cols + j
                faces += [(a, b, c), (a, c, d)]
    for (x, r), flip in ((polylines[0][0], True), (polylines[-1][-1], False)):
        base = len(verts)
        verts += [(x, r * math.cos(p), r * math.sin(p)) for p in phi[:-1]]
        verts.append((x, 0.0, 0.0))
        uv += [(0.5, 0.003)] * (n_phi + 1)
        centre = base + n_phi
        for j in range(n_phi):
            a, b = base + j, base + (j + 1) % n_phi
            faces.append((centre, b, a) if flip else (centre, a, b))
    return np.asarray(verts), np.asarray(faces), np.asarray(uv)


def cam_outline(n: int = N_CAM) -> np.ndarray:
    """Outline (n, 2) of one cam, counter-clockwise, nose towards +y, starting at the middle of the nose.

    A tangent cam: the base circle (LOBE_BASE) and a nose circle (LOBE_NOSE_R) whose far point is at LOBE_NOSE from
    the axis, joined by the two straight flanks tangent to both.
    """
    d = LOBE_NOSE - LOBE_NOSE_R  # centre of the nose circle
    alpha = math.acos((LOBE_BASE - LOBE_NOSE_R) / d)  # direction of the flanks' normals
    n_nose, n_flank = max(3, n // 8), max(1, n // 13)
    n_base = n - 2 * n_nose - 2 * n_flank + 1
    nose_up = [(d + LOBE_NOSE_R * math.cos(a), LOBE_NOSE_R * math.sin(a)) for a in np.linspace(0.0, alpha, n_nose)]
    base = [(LOBE_BASE * math.cos(a), LOBE_BASE * math.sin(a)) for a in np.linspace(alpha, 2 * math.pi - alpha, n_base)]
    nose_down = [(x, -y) for x, y in reversed(nose_up[1:])]

    def flank(p, q) -> list[tuple[float, float]]:
        return [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0.0, 1.0, n_flank + 2)[1:-1]]

    pts = nose_up + flank(nose_up[-1], base[0]) + base + flank(base[-1], nose_down[0]) + nose_down
    if len(pts) != n:
        raise ValueError("a cam outline needs at least 16 points")
    return np.asarray(pts)


def _lobe(x: float, phase: float, n: int = N_CAM) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One cam: :func:`cam_outline` turned by ``phase`` and extruded over the lobe's thickness, its two rims broken
    by a chamfer.

    Texture: the lower half of the map is the ground flank (u = angle of the surface normal in turns), the
    upper half the flat faces (planar map).
    """
    out = cam_outline(n)
    c, s = math.cos(phase), math.sin(phase)
    ring = out @ np.array([[c, s], [-s, c]])
    radius = np.linalg.norm(ring, axis=1, keepdims=True)
    inner = ring * (1.0 - CHAMFER / radius)
    verts: list[tuple[float, float, float]] = []
    uv: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []

    # A straight flank presents one normal across its width. Align its finish with the
    # journals even when a pair of lobes is indexed a quarter turn around the blank.
    tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    u = np.unwrap(np.arctan2(-tangent[:, 0], tangent[:, 1])) / math.tau
    u = np.append(u, u[0] + 1.0)

    def strip(rows: list[tuple[float, np.ndarray, float]]) -> None:
        """Rings (x, outline, v) joined into one smooth strip, the seam at the nose duplicated."""
        base = len(verts)
        for xr, pts, v in rows:
            for j in range(n + 1):
                py, pz = pts[j % n]
                verts.append((xr, py, pz))
                uv.append((u[j], v))
        for i in range(len(rows) - 1):
            for j in range(n):
                a, b = base + i * (n + 1) + j, base + i * (n + 1) + j + 1
                d_, c_ = base + (i + 1) * (n + 1) + j, base + (i + 1) * (n + 1) + j + 1
                faces.extend([(a, b, c_), (a, c_, d_)])

    lo, hi = x - LOBE_HALF, x + LOBE_HALF
    strip([(lo, inner, 0.62), (lo + CHAMFER, ring, 0.66)])
    strip([(lo + CHAMFER, ring, 0.72), (hi - CHAMFER, ring, 0.96)])
    strip([(hi - CHAMFER, ring, 0.66), (hi, inner, 0.62)])
    for xr, flip in ((lo, True), (hi, False)):  # faces: own vertices, planar uv in the upper half
        base = len(verts)
        for py, pz in inner:
            verts.append((xr, py, pz))
            uv.append((0.5 + py / 0.1, 0.25 + pz / 0.1))
        centre = len(verts)
        verts.append((xr, 0.0, 0.0))
        uv.append((0.5, 0.25))
        for j in range(n):
            a, b = base + j, base + (j + 1) % n
            faces.append((centre, b, a) if flip else (centre, a, b))
    return np.asarray(verts), np.asarray(faces), np.asarray(uv)


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    with path.open("w") as out:
        np.savetxt(out, np.asarray(vertices, dtype=np.float32), fmt="v %.6g %.6g %.6g")
        obj_uv = np.asarray(uv, dtype=np.float64).copy()
        obj_uv[:, 1] = 1.0 - obj_uv[:, 1]  # MuJoCo's OBJ reader converts v to 1 - v
        np.savetxt(out, obj_uv, fmt="vt %.5f %.5f")
        for a, b, c in faces + 1:
            out.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def _merge(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, faces, uvs, base = [], [], [], 0
    for v, f, t in parts:
        verts.append(v)
        faces.append(f + base)
        uvs.append(t)
        base += len(v)
    return np.vstack(verts), np.vstack(faces), np.vstack(uvs)


def _ends(shape: CamshaftShape) -> tuple[float, float]:
    return -2 * JOURNAL_PITCH - shape.tail_neg, 2 * JOURNAL_PITCH + shape.tail_pos


def _step(x: float, side: int, r_low: float, r_high: float) -> list[list[tuple[float, float]]]:
    """Polylines of a shoulder at ``x`` rising from ``r_low`` to ``r_high``; the higher part lies towards ``side``
    (+1: larger x). A small fillet at the root, the flat shoulder, a chamfer at the rim, in that order."""
    f = 0.0008
    return [
        [(x - side * 2 * f, r_low), (x - side * 0.6 * f, r_low + 0.25 * f), (x, r_low + 1.2 * f)],
        [(x, r_low + 1.2 * f), (x, r_high - CHAMFER)],
        [(x, r_high - CHAMFER), (x + side * CHAMFER, r_high)],
    ]


def _land(x_lo: float, x_hi: float, r_core: float, r: float) -> list[list[tuple[float, float]]]:
    """A raised land (journal or collar) between ``x_lo`` and ``x_hi``, as polylines running towards +x."""
    up = _step(x_lo, 1, r_core, r)
    down = [list(reversed(seg)) for seg in reversed(_step(x_hi, -1, r_core, r))]
    return [*up, [(x_lo + CHAMFER, r), (x_hi - CHAMFER, r)], *down]


def _core_profile(shape: CamshaftShape) -> list[list[tuple[float, float]]]:
    """Core, journals, collar and the two ends as polylines of (x, r), from the -x end to the +x end.

    Journals and the collar have chamfered rims and a fillet at the root; both end faces carry a centre hole; the
    +x end beyond the collar is a drive nose turned down to NOSE_R (the key on it is a separate shape).
    """
    end_neg, end_pos = _ends(shape)
    hole_r, hole_d = CENTRE_HOLE
    lands = []
    for i, x in enumerate(journal_x()):
        h = CENTRE_JOURNAL_HALF if i == 2 else JOURNAL_HALF
        lands.append((x - h, x + h, shape.journal_r))
    xc = end_pos - COLLAR_FROM_END
    lands.append((xc - COLLAR_HALF, xc + COLLAR_HALF, COLLAR_R))
    out: list[list[tuple[float, float]]] = [
        [(end_neg + hole_d, 0.0008), (end_neg, hole_r)],  # centre hole
        [(end_neg, hole_r), (end_neg, CORE_R - CHAMFER)],  # end face
        [(end_neg, CORE_R - CHAMFER), (end_neg + CHAMFER, CORE_R)],
    ]
    # Turned tail with a narrow relief behind the end face. Keep the end plane intact.
    at = end_neg + 0.010
    out += [
        [(end_neg + CHAMFER, CORE_R), (at - 0.003, CORE_R)],
        [(at - 0.003, CORE_R), (at - 0.0025, CORE_R - 0.001), (at - 0.0005, CORE_R - 0.001), (at, CORE_R)],
    ]
    for x_lo, x_hi, r in lands:
        land = _land(x_lo, x_hi, CORE_R, r)
        out.append([(at, CORE_R), land[0][0]])  # the as-cast core up to this land
        out += land
        at = land[-1][-1][0]
    nose = end_pos - NOSE_LEN
    out += [
        [(at, CORE_R), (nose - CHAMFER, CORE_R)],
        [(nose - CHAMFER, CORE_R), (nose, CORE_R - CHAMFER)],
        [(nose, CORE_R - CHAMFER), (nose, NOSE_R)],
        [(nose, NOSE_R), (end_pos - CHAMFER, NOSE_R)],
        [(end_pos - CHAMFER, NOSE_R), (end_pos, NOSE_R - CHAMFER)],
        [(end_pos, NOSE_R - CHAMFER), (end_pos, hole_r)],
        [(end_pos, hole_r), (end_pos - hole_d, 0.0008)],
    ]
    return out


def _key(shape: CamshaftShape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The drive key on the nose: a small bar with eased edges, its top at the core's radius."""
    from deploybench.tasks.common.assets import geometry as meshkit

    x0, x1 = _ends(shape)
    length, width, height = KEY
    verts, faces = meshkit.rounded_box((length, width, height + 0.002), 0.0005, 2)
    x = x1 - NOSE_LEN / 2
    verts = verts + np.array([x, 0.0, NOSE_R + height - (height + 0.002) / 2])
    area = np.linalg.norm(
        np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]), axis=1
    )
    uv = np.column_stack([np.full(len(verts), 0.5), np.full(len(verts), _axial_v(x, x0, x1))])
    return verts, faces[area > 1e-12], uv


def _steel(u: np.ndarray) -> np.ndarray:
    """Approximate broad shop reflections around a turned surface in the non-PBR viewer.

    The bands repeat around the axis and are fixed to the part. Specular light still moves
    with the view. Use the same angular function for cam flanks and bearing surfaces.
    """
    t = (u * 3) % 1
    tone = 0.35 + 0.09 * np.cos(math.tau * (t - 0.14))
    for centre, width, gain in ((0.21, 0.065, 0.44), (0.36, 0.09, -0.16), (0.69, 0.13, 0.19), (0.81, 0.026, 0.27)):
        tone += gain * np.exp(-(((t - centre) / width) ** 2))
    return tone[..., None] * np.array([0.94, 0.98, 1.03])


def _core_map(shape: CamshaftShape) -> np.ndarray:
    """Oiled casting, ground lands and painted oil ports. Axial rows and circumferential columns."""
    rng = np.random.default_rng(shape.phase_seed + 1)
    x0, x1 = _ends(shape)
    v = (np.arange(TEX_H)[:, None] + 0.5) / TEX_H
    u = (np.arange(TEX_W)[None, :] + 0.5) / TEX_W
    x = x0 + (v - END_MAP) / (1 - END_MAP) * (x1 - x0)
    ground = _steel(u) * rng.normal(1, 0.055, x.shape)[..., None]
    grain = _noise(rng, (TEX_H, TEX_W), (210, 26))
    img = (0.41 * ground + [0.055, 0.051, 0.046]) * (1 + 0.23 * grain[..., None])
    for xl in lobe_x():
        gap = np.maximum(np.abs(x - xl) - LOBE_HALF, 0)
        img *= (1 - 0.46 * np.exp(-gap / 0.0025))[..., None]
    lands = [(xj, CENTRE_JOURNAL_HALF if i == 2 else JOURNAL_HALF) for i, xj in enumerate(journal_x())]
    lands.append((x1 - COLLAR_FROM_END, COLLAR_HALF))
    for i, (xj, half) in enumerate(lands):
        edge = half - np.abs(x - xj)
        img *= (1 - 0.42 * np.exp(np.minimum(edge, 0) / 0.002))[..., None]
        img = np.where((edge >= 0)[..., None], ground, img)
        # Narrow polished edge and a dark witness line left at the shoulder.
        img += (0.23 * np.exp(-(((edge - 0.00055) / 0.0005) ** 2)))[..., None]
        img *= (1 - 0.42 * np.exp(-(((edge - 0.0015) / 0.00028) ** 2)))[..., None]
        if i < N_JOURNALS:
            # Opposing mouths of a cross drilling with a bright countersink.
            arc = ((u - 0.16 + 0.25) % 0.5 - 0.25) * math.tau * shape.journal_r
            r = np.hypot(x - xj, arc)
            img = surfaces.mix(img, (0.76, 0.77, 0.78), surfaces.smooth(0.0026, 0.002, r))
            img = surfaces.mix(img, (0.035, 0.036, 0.04), surfaces.smooth(0.002, 0.0016, r))
    turned = (x > x1 - NOSE_LEN) | (x < x0 + 0.010)
    img = np.where(turned[..., None], 0.86 * ground, img)
    img *= np.where((x > x0 + 0.007) & (x < x0 + 0.010), 0.42, 1.0)[..., None]
    # End caps use radius for v so the lathe marks run concentrically into the centre holes.
    radius = v * CORE_R / END_MAP
    face = 0.33 + 0.48 * ground + 0.045 * np.sin(radius[..., None] * math.tau / 0.00045)
    face *= (0.12 + 0.88 * surfaces.smooth(0.0027, CENTRE_HOLE[0], radius))[..., None]
    img = np.where((v < END_MAP)[..., None], face, img)
    oil = _noise(rng, (TEX_H, TEX_W), (20, 3))
    return surfaces.mix(img, (0.18, 0.14, 0.08), 0.22 * np.maximum(oil, 0))


def _cam_map(seed: int) -> np.ndarray:
    """A planar cast cheek above a strip of ground steel and bright bevels."""
    rng = np.random.default_rng(seed)
    size = 256
    half = size // 2
    v, u = np.mgrid[:half, :size] / size
    radius = np.hypot(u - 0.5, v - 0.25) * 0.1
    grain = _noise(rng, (half, size), (40, 80))
    face = (0.21 + grain * 0.045) * (0.5 + 0.5 * surfaces.smooth(CORE_R, CORE_R + 0.003, radius))
    flank = _steel(u) * rng.normal(1.0, 0.042, (half, 1, 1))
    flank[v < 0.19] += 0.23
    return np.vstack([face[..., None] * np.array([0.98, 0.96, 0.94]), flank])


def lobe_phases(shape: CamshaftShape) -> list[float]:
    """Angle of each cam's nose about the axis: the two cams of a cylinder point the same way (two valves), and
    the four cylinders follow each other by a quarter turn in firing order."""
    phase0 = float(np.random.default_rng(shape.phase_seed).uniform(0, 2 * math.pi))
    return [phase0 + CAM_ORDER[k // 2] for k in range(N_LOBES)]


def _write_meshes(shape: CamshaftShape, directory: Path) -> None:
    x0, x1 = _ends(shape)
    core = _revolve(_core_profile(shape), x0, x1)
    _write_obj(directory / "visual_core.obj", *_merge([core, _key(shape)]))
    lobes = [_lobe(x, phase) for x, phase in zip(lobe_x(), lobe_phases(shape), strict=True)]
    _write_obj(directory / "visual_lobes.obj", *_merge(lobes))


def _write_textures(shape: CamshaftShape, directory: Path) -> None:
    surfaces.save_map(directory / "tex_core.png", _core_map(shape))
    surfaces.save_map(directory / "tex_cam.png", _cam_map(shape.phase_seed + 2))


# --------------------------------------------------------------------------- MJCF


def build_camshaft_asset(shape: CamshaftShape, mass: float, friction: float, directory: Path) -> None:
    """Write a portable MJCF object (free body), visual OBJ meshes and UV maps."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_meshes(shape, directory)
    _write_textures(shape, directory)
    length = shape.length
    col = f'friction="{friction:.17g} 0.1 0.0001" condim="4" group="3" rgba="0.3 0.3 0.35 1" density="0" contype="2" conaffinity="1"'
    geoms = [
        f'<geom name="core" type="cylinder" size="{CORE_R:.4f} {length / 2:.4f}" '
        f'pos="{(shape.tail_pos - shape.tail_neg) / 2:.5f} 0 0" quat="0.7071068 0 0.7071068 0" {col}/>'
    ]
    for i, x in enumerate(journal_x()):
        h = CENTRE_JOURNAL_HALF if i == 2 else JOURNAL_HALF
        geoms.append(
            f'<geom name="journal{i}" type="cylinder" size="{shape.journal_r:.4f} {h:.4f}" pos="{x:.4f} 0 0" '
            f'quat="0.7071068 0 0.7071068 0" {col}/>'
        )
    for k, x in enumerate(lobe_x()):
        geoms.append(
            f'<geom name="lobe{k}" type="cylinder" size="{LOBE_COLLISION_R:.4f} {LOBE_HALF:.4f}" pos="{x:.4f} 0 0" '
            f'quat="0.7071068 0 0.7071068 0" {col}/>'
        )
    xc = 2 * JOURNAL_PITCH + shape.tail_pos - COLLAR_FROM_END
    geoms.append(
        f'<geom name="collar" type="cylinder" size="{COLLAR_R:.4f} {COLLAR_HALF:.4f}" pos="{xc:.4f} 0 0" '
        f'quat="0.7071068 0 0.7071068 0" {col}/>'
    )
    ixx = 0.5 * mass * LOBE_COLLISION_R**2
    iyy = mass * (3 * LOBE_COLLISION_R**2 + length**2) / 12
    vis = 'contype="0" conaffinity="0" density="0" group="2"'
    newline = "\n"
    (directory / "model.xml").write_text(f"""<mujoco model="camshaft">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="t_steel" type="2d" file="tex_core.png"/>
    <texture name="t_cam" type="2d" file="tex_cam.png"/>
    <material name="steel" texture="t_steel" specular="0.45" shininess="0.55"/>
    <material name="cam" texture="t_cam" specular="0.4" shininess="0.5"/>
    <mesh name="core" file="visual_core.obj"/>
    <mesh name="lobes" file="visual_lobes.obj"/>
  </asset>
  <worldbody>
    <body name="body">
      <freejoint name="free"/>
      <inertial pos="0 0 0" mass="{mass:.17g}" diaginertia="{ixx:.9g} {iyy:.9g} {iyy:.9g}"/>
{newline.join("      " + g for g in geoms)}
      <geom name="visual_core" type="mesh" mesh="core" material="steel" {vis}/>
      <geom name="visual_lobes" type="mesh" mesh="lobes" material="cam" {vis}/>
    </body>
  </worldbody>
</mujoco>
""")


def camshaft_asset(
    shape: CamshaftShape, mass: float, friction: float, *, model_dir: str = "objects/camshaft/v0"
) -> Path:
    parameters = camshaft_parameters(shape, mass, friction)
    relative = f"{model_dir}/{parameter_key(parameters)}"
    return resolve_model(relative, parameters, lambda d: build_camshaft_asset(shape, mass, friction, d))
