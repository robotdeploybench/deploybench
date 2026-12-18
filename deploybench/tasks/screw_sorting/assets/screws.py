"""Loose small parts of the screw-sorting task: three lengths of one steel screw, drawn by code.

Three lengths of an M3 hexagon socket head cap screw (DIN 912 / ISO 4762) are sorted
(``ScrewSorting-v0``): M3 x 10, M3 x 20 and M3 x 40. Nominal dimensions of the standard; the types
differ in length only (``tasks/screw_sorting/params.py``).

Body frame: origin at the centre of mass, +z along the axis towards the head. Collision is two
cylinders (shank, head), so a small part rests and rolls without the jitter of a tiny convex mesh;
the visual mesh and its zinc texture are drawn here, for looks only (artistic, not measured): a flat chamfered
tip, a helical thread, the plain shank DIN 912 leaves on a long screw, a knurled head with eased rims and a
hexagon socket. Every drawn vertex lies inside the two collision cylinders. MuJoCo has no environment
reflections, so the bright and dark bands a polished part shows are painted around it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import parameter_key, resolve_model

STEEL_DENSITY = 7850.0  # kg/m^3 (handbook value for steel)
_SEGMENTS = 16  # facets around the shank
_HEAD_SEGMENTS = 48  # two facets per straight knurl, eight per socket flat
_PITCH = 0.0005  # m: coarse thread pitch of M3
_UNDERHEAD = 0.0004  # m: the thread's run-out under the head
_TIP = 0.0003  # m: chamfer at the tip
_V_THREAD = (0.045, 0.175)  # root and crest, repeated on each helical turn
_V_BODY = 0.84  # top face of the head
_V_SOCKET = (0.88, 0.97)  # texture rows of the socket's mouth and bottom (painted dark)
_THREAD_DEPTH = 0.00027  # m: radial relief below the nominal 3 mm diameter
LOOK = 7  # bump when the drawn mesh or texture changes
ROLLING_FRICTION = 0.0003  # MuJoCo rolling coefficient (m): without it a cylinder rolls on for ever


@dataclass(frozen=True)
class ScrewType:
    """One fastener type. Lengths in m; ``length`` is overall (tip to head top)."""

    name: str
    kind: int  # index of the type (and of its compartment)
    length: float
    shank_d: float
    head_d: float
    head_h: float
    socket_af: float  # hexagon socket, across the flats
    socket_depth: float
    finish: str  # "zinc" or "black"

    @property
    def shank_len(self) -> float:
        return self.length - self.head_h

    @property
    def shank_mass(self) -> float:
        return STEEL_DENSITY * math.pi * (self.shank_d / 2) ** 2 * self.shank_len

    @property
    def head_mass(self) -> float:
        socket = math.sqrt(3) / 2 * self.socket_af**2 * self.socket_depth
        return STEEL_DENSITY * (math.pi * (self.head_d / 2) ** 2 * self.head_h - socket)

    @property
    def mass(self) -> float:
        return self.shank_mass + self.head_mass

    @property
    def com_from_tip(self) -> float:
        """Centre of mass along the axis, measured from the tip."""
        s, h = self.shank_mass, self.head_mass
        return (s * self.shank_len / 2 + h * (self.shank_len + self.head_h / 2)) / (s + h)

    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def radius(self) -> float:
        """Largest radius (the head's)."""
        return max(self.head_d, self.shank_d) / 2


def _m3(kind: int, nominal_mm: int) -> ScrewType:
    """DIN 912 M3: head 5.5 x 3.0 mm, socket 2.5 mm across the flats; ``nominal_mm`` is the length under the head."""
    return ScrewType(
        f"din912_m3x{nominal_mm}", kind, (nominal_mm + 3) / 1000, 0.0030, 0.0055, 0.0030, 0.0025, 0.0013, "zinc"
    )


SCREW_TYPES: tuple[ScrewType, ...] = (_m3(0, 10), _m3(1, 20), _m3(2, 40))


def screw_parameters(t: ScrewType, friction: float) -> dict:
    return {"screw": asdict(t), "friction": friction, "rolling": ROLLING_FRICTION, "segments": _SEGMENTS, "look": LOOK}


def _hex_radius(af: float, angle: float) -> float:
    """Radius of a hexagon (``af`` across the flats, a corner at angle 0) at ``angle``."""
    return af / 2 / math.cos((angle % (math.pi / 3)) - math.pi / 6)


class _Turned:
    """Triangles of a turned part about z, with (u, v): u around the axis, v the texture row.

    ``band`` appends rings of ``segments`` + 1 vertices (the seam column is doubled for the texture) and joins
    them; the rings of one band share their vertices (smooth shading), two bands never do (a sharp edge)."""

    def __init__(self) -> None:
        self.segments = _SEGMENTS
        self.verts: list[tuple[float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.faces: list[tuple[int, int, int]] = []

    def band(self, rings: list[tuple], columns: range | None = None) -> None:
        """``rings``: (radius or f(angle), z or f(u), v) from the tip towards the head; ``columns`` limits the band
        to a sector (a flat of the socket)."""
        n = self.segments
        cols = list(columns) if columns is not None else list(range(n + 1))
        base = len(self.verts)
        for radius, z, v in rings:
            for j in cols:
                a = 2 * math.pi * j / n
                r = radius(a) if callable(radius) else radius
                self.verts.append((r * math.cos(a), r * math.sin(a), z(j / n) if callable(z) else z))
                self.uvs.append((j / n, v))
        w = len(cols)
        for i in range(len(rings) - 1):
            for j in range(w - 1):
                a, b = base + i * w + j, base + i * w + j + 1
                c, d = a + w, b + w
                self.faces += [(a, b, d), (a, d, c)]

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v, f = np.array(self.verts), np.array(self.faces)
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
        return v, f[area > 1e-13], np.array(self.uvs)  # the axis points and the thread's ends leave slivers


def thread_length(t: ScrewType) -> float:
    """Threaded length (m): DIN 912 threads a screw up to the head when it is short, else over b = 2 d + 12 mm."""
    return min(t.shank_len - _UNDERHEAD - _TIP, 2 * t.shank_d + 0.012)


def _mesh(t: ScrewType) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Visual mesh (artistic, inside the two collision cylinders): flat chamfered tip, a helical V thread, a plain
    shank where the standard leaves one, a knurled head with eased rims and a hexagon
    socket with a chamfered mouth and a drill point. Returns vertices, triangles and (u, v)."""
    m = _Turned()
    z0 = -t.com_from_tip
    end = z0 + t.shank_len  # underside of the head
    top = end + t.head_h
    r, hr = t.shank_d / 2, t.head_d / 2
    root = r - _THREAD_DEPTH

    # Keep the end faces off the texture wrap seam. The short lead-in and the
    # run-out fade the crests down to the root over half a pitch.
    start = z0 + _TIP
    stop = start + thread_length(t)
    m.band([(0.0, z0, 0.25), (root * 0.86, z0, 0.25)])
    m.band([(root * 0.86, z0, 0.22), (root, start, _V_THREAD[0])])

    def thread_ring(z: float, crest: bool) -> tuple:
        def height(u: float) -> float:
            return min(max(z + _PITCH * u, start), stop)

        def radius(a: float) -> float:
            h = height(a / math.tau)
            fade = min(1.0, 2 * min(h - start, stop - h) / _PITCH)
            return root + fade * _THREAD_DEPTH if crest else root

        return radius, height, _V_THREAD[int(crest)]

    # Truncated crest (pitch / 8) between two flanks. Map each flank across
    # the same strip of zinc so the dark root follows the helix through the seam.
    rings = []
    turns = math.ceil(thread_length(t) / _PITCH)
    for i in range(-1, turns):
        z = start + i * _PITCH
        rings += [thread_ring(z, False), thread_ring(z + 7 * _PITCH / 16, True), thread_ring(z + 9 * _PITCH / 16, True)]
    rings.append(thread_ring(stop, False))
    m.band(rings)
    shank = [(root, stop, 0.24)]
    if end - stop > 0.001:
        shank.append((r, stop + 0.0003, 0.26))
    shank.append((r, end, 0.52))
    m.band(shank)

    # A continuous bearing face closes the underside. The finer head rings
    # carry 24 straight serrations between two narrow turned lands.
    m.segments = _HEAD_SEGMENTS
    c = 0.00016

    # Every third head vertex lines up with a shank vertex. Interpolate
    # in between on the shank flats so the finer ring leaves no hairline gap.
    def shoulder(a: float) -> float:
        half = math.pi / _SEGMENTS
        return r * math.cos(half) / math.cos(a % (2 * half) - half)

    m.band([(shoulder, end, 0.53), (hr - c, end, 0.53)])
    m.band([(hr - c, end, 0.54), (hr, end + c, 0.57)])

    def knurl(a: float) -> float:
        return hr - (0.00013 if round(a / math.tau * _HEAD_SEGMENTS) % 2 else 0.0)

    k0, k1 = end + 0.00048, top - 0.00058
    m.band(
        [
            (hr, end + c, 0.57),
            (hr, k0 - 0.0001, 0.59),
            (knurl, k0, 0.61),
            (knurl, k1, 0.73),
            (hr, k1 + 0.0001, 0.75),
            (hr, top - 0.0003, 0.77),
        ]
    )
    m.band([(hr, top - 0.0003, 0.77), (hr - 0.00024, top - 0.00006, 0.79), (hr - 0.00036, top, 0.81)])
    af = t.socket_af

    def mouth(a: float) -> float:
        return _hex_radius(af * 1.12, a)

    def hexagon(a: float) -> float:
        return _hex_radius(af, a)

    m.band([(hr - 0.00036, top, 0.81), (mouth, top, _V_BODY)])
    # socket: chamfered mouth, six flat walls (each with its own vertices: sharp corners), drill point
    zm, zb = top - 0.00012, top - t.socket_depth
    per_flat = _HEAD_SEGMENTS // 6
    for f in range(6):
        cols = range(f * per_flat, (f + 1) * per_flat + 1)
        m.band([(mouth, top, _V_SOCKET[0]), (hexagon, zm, _V_SOCKET[0] + 0.01)], cols)
        m.band([(hexagon, zm, _V_SOCKET[0] + 0.01), (hexagon, zb, _V_SOCKET[1])], cols)
    m.band([(hexagon, zb, _V_SOCKET[1]), (0.0, zb - 0.0004, 0.98)])
    return m.arrays()


def _texture(finish: str, seed: int) -> np.ndarray:
    """Polished zinc or black oxide: around the part (columns are u) a bright and a dark band, the
    reflections of a lit room; fine grain along the axis."""
    rng = np.random.default_rng(seed)
    n = 192
    u = np.arange(n) / n
    v = np.arange(n)[:, None] / n

    def lobe(c: float, w: float) -> np.ndarray:  # periodic bump around the part
        d = (u - c + 0.5) % 1.0 - 0.5
        return np.exp(-((d / w) ** 2))

    if finish == "zinc":
        # blue-white zinc plate: a window-like highlight, a dark floor reflection, a faint second sheen
        base = np.array((0.52, 0.54, 0.55))
        bands = (
            1.0
            + 1.1 * lobe(0.18, 0.05)
            + 0.6 * lobe(0.40, 0.07)
            - 0.70 * lobe(0.59, 0.09)
            + 0.98 * lobe(0.73, 0.035)
            - 0.48 * lobe(0.90, 0.07)
        )
        tint = np.array((0.97, 1.0, 1.04))
    else:
        # black oxide: dark with a broad, weak sheen and a brown-blue cast
        base = np.array((0.12, 0.125, 0.14))
        bands = 1.0 + 1.1 * lobe(0.22, 0.07) + 0.3 * lobe(0.45, 0.12) - 0.3 * lobe(0.68, 0.15)
        tint = np.array((1.03, 1.0, 0.97))
    streak = (1.0 + 0.05 * rng.standard_normal(n)) * bands  # grain along the axis
    img = base * tint * streak[None, :, None] * np.ones((n, n, 1))
    img *= 1.0 + 0.035 * rng.standard_normal((n, 1, 1))  # ring-to-ring variation along the axis
    # fine machining marks around the part and sparse bright wear specks (artistic, drawn by code)
    marks = (rng.random((n, 1)) < 0.12) * rng.uniform(-0.10, 0.12, (n, 1))
    img *= (1.0 + marks)[..., None]
    specks = (rng.random((n, n)) < 0.012) * rng.uniform(0.15, 0.4, (n, n))
    img += specks[..., None] * (0.5 if finish == "zinc" else 0.25)
    # Small radii receive little reflected light. Match the grooves to their
    # angular positions on the head, leaving the turned lands bright.
    relief = np.interp(
        v,
        [*_V_THREAD, 0.24, 0.49, 0.52, 0.57, 0.79, _V_BODY, *_V_SOCKET],
        [0.35, 1.62, 1.0, 1.0, 0.55, 1.2, 1.28, 0.86, 0.46, 0.12],
    )
    teeth = 0.82 + 0.42 * np.cos(math.tau * (_HEAD_SEGMENTS // 2) * u)
    img *= (relief * np.where((v >= 0.60) & (v < 0.74), teeth, 1.0))[..., None]
    return np.clip(img, 0.0, 1.0)


def material_finish(finish: str) -> str:
    """Specular and shininess of a finish (MJCF material attributes)."""
    return 'specular="1.0" shininess="0.85"' if finish == "zinc" else 'specular="0.55" shininess="0.6"'


def _contact(friction: float) -> str:
    return f'condim="6" friction="{friction:.9g} 0.005 {ROLLING_FRICTION:.9g}" group="3" rgba="0.6 0.6 0.65 1"'


def build_screw_asset(t: ScrewType, friction: float, directory: Path) -> None:
    """Portable MJCF (``model.xml``) with ``visual.obj`` and ``texture.png``."""
    from deploybench.tasks.common.assets.fixtures.surfaces import save_map

    directory.mkdir(parents=True, exist_ok=True)
    verts, faces, uv = _mesh(t)
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in verts]
    lines += [f"vt {u:.6f} {1.0 - v:.6f}" for u, v in uv]  # MuJoCo's OBJ reader flips v
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    (directory / "visual.obj").write_text("\n".join(lines) + "\n")
    save_map(directory / "texture.png", _texture(t.finish, 100 + t.kind))
    zc = t.com_from_tip
    parts = [
        f'<geom name="shank" type="cylinder" size="{t.shank_d / 2:.6f} {t.shank_len / 2:.6f}" '
        f'pos="0 0 {t.shank_len / 2 - zc:.6f}" mass="{t.shank_mass:.9g}" {_contact(friction)}/>'
    ]
    parts.append(
        f'<geom name="head" type="cylinder" size="{t.head_d / 2:.6f} {t.head_h / 2:.6f}" '
        f'pos="0 0 {t.shank_len + t.head_h / 2 - zc:.6f}" mass="{t.head_mass:.9g}" {_contact(friction)}/>'
    )
    geoms = "\n      ".join(parts)
    (directory / "model.xml").write_text(f"""<mujoco model="{t.name}">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="tex" type="2d" file="texture.png"/>
    <material name="mat" texture="tex" {material_finish(t.finish)}/>
    <mesh name="vis" file="visual.obj"/>
  </asset>
  <worldbody>
    <body name="body">
      <freejoint name="free"/>
      {geoms}
      <geom name="visual" type="mesh" mesh="vis" material="mat" contype="0" conaffinity="0" density="0" group="2"/>
    </body>
  </worldbody>
</mujoco>
""")


def screw_asset(t: ScrewType, friction: float, *, model_dir: str = "objects/screws/v0") -> Path:
    parameters = screw_parameters(t, friction)
    relative = f"{model_dir}/{parameter_key(parameters)}"
    return resolve_model(relative, parameters, lambda d: build_screw_asset(t, friction, d))
