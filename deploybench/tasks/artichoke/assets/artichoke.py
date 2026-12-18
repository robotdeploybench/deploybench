"""Procedural globe-artichoke meshes for the loading task (visual mesh + convex collision hull).

Each head is a solid of revolution with spirally arranged, overlapping bracts (phyllotaxis at
the golden angle), a closed, slightly pointed top, a narrow base (receptacle) and a short cut
stem. Every pool artichoke gets its own random instance (size, proportions, bract layout,
colour), so the pile does not look cloned.

Size: the caliber is the head's widest width across the bracts, so the head is scaled radially
until the widest horizontal width of the visual mesh, and of the collision hull, equals
``ArtichokeShape.diameter``. Grasp feasibility (gripper stroke) and funnel seating then follow
the sampled caliber distribution of the evidence card.

Frame: z is the head axis, z = 0 at the cut end of the stem, head tip at z = stem_len + height.
Exported meshes retain this frame; loading them does not move the body origin.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import trimesh

from deploybench.core.assets import parameter_key, resolve_model

GOLDEN = math.radians(137.507764)


@dataclass
class ArtichokeShape:
    diameter: float  # m, caliber: widest head width across the bracts
    height: float  # m, head height (receptacle base to tip)
    stem_len: float  # m, cut stem left on the head
    stem_diam: float  # m
    n_bracts: int
    seed: int


def _profile(s: np.ndarray, base_frac: float, widest_at: float, top_frac: float) -> np.ndarray:
    """Normalised head radius r/(D/2) along the normalised height s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    lower = base_frac + (1.0 - base_frac) * np.sin(0.5 * math.pi * np.clip(s / widest_at, 0, 1)) ** 0.9
    u = np.clip((s - widest_at) / (1.0 - widest_at), 0.0, 1.0)
    upper = np.clip(1.0 - u**1.7, 0.0, 1.0) ** 0.62 * (1.0 - top_frac) + top_frac * (1.0 - u)
    return np.where(s <= widest_at, lower, upper)


def widest_width(points: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Widest horizontal width of a point set (its diameter in the xy-plane) and the pair spanning it.

    This is the width the gripper jaws must span in the worst orientation about the head axis.
    A point of the spanning pair lies at least ``width - r_max`` from the z axis (triangle
    inequality), so only those candidates are compared pairwise.
    """
    xy = np.asarray(points, dtype=float)[:, :2]
    r = np.hypot(xy[:, 0], xy[:, 1])
    lower = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])))  # any span bounds the width from below
    cand = np.flatnonzero(r >= lower - r.max() - 1e-12)
    p = xy[cand]
    d2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(axis=-1)
    a, b = np.unravel_index(int(np.argmax(d2)), d2.shape)
    return float(math.sqrt(d2[a, b])), (int(cand[a]), int(cand[b]))


def make_artichoke(shape: ArtichokeShape, n_s: int = 64, n_phi: int = 96) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return (visual mesh with vertex colours, convex collision hull), both in the stem frame."""
    import trimesh

    rng = np.random.default_rng(shape.seed)
    H = shape.height
    z0 = shape.stem_len
    base_frac = rng.uniform(0.22, 0.32)
    widest = rng.uniform(0.36, 0.46)
    top_frac = rng.uniform(0.10, 0.18)

    # bract centres: spiral from the base to just below the tip
    n_b = shape.n_bracts
    k = np.arange(n_b)
    b_s = 0.02 + 0.86 * (k / (n_b - 1)) ** 0.9
    b_phi = (k * GOLDEN + rng.uniform(0, 2 * math.pi)) % (2 * math.pi)
    b_w = (2 * math.pi / 6.5) * (1.10 - 0.55 * b_s) * rng.uniform(0.85, 1.15, n_b)  # angular half-width
    b_h = 0.22 * (1.1 - 0.3 * b_s) * rng.uniform(0.85, 1.15, n_b)  # extent along s
    b_amp = 0.16 * rng.uniform(0.75, 1.15, n_b)
    b_tone = rng.uniform(-1.0, 1.0, n_b)

    s = np.linspace(0.0, 1.0, n_s)
    phi = np.linspace(0.0, 2 * math.pi, n_phi, endpoint=False)
    S, PHI = np.meshgrid(s, phi, indexing="ij")
    disp = np.zeros_like(S)
    edge = np.zeros_like(S)  # 0 = bract centre, 1 = tip/edge (for colouring)
    tone = np.zeros_like(S)
    for i in range(n_b):
        dphi = (PHI - b_phi[i] + math.pi) % (2 * math.pi) - math.pi
        ds = S - b_s[i]
        # scale-like bract: grows from its base (t = 0) to a rounded tip (t = 1) that stands proud
        t = (ds + b_h[i]) / (1.15 * b_h[i])
        inside_s = (t > 0) & (t < 1)
        width = b_w[i] * np.clip(np.sin(math.pi * np.clip(t, 0, 1) ** 0.55), 0, None) ** 0.6
        lat = np.clip(1.0 - (dphi / np.maximum(width, 1e-6)) ** 2, 0.0, None)
        bump = b_amp[i] * np.where(inside_s, np.clip(t, 0.0, 1.0) ** 1.1 * np.sqrt(lat), 0.0)
        sel = bump > disp
        disp = np.where(sel, bump, disp)
        rim = np.clip((t - 0.86) / 0.14, 0, 1) + 0.6 * np.clip((0.25 - lat) / 0.25, 0, 1)
        edge = np.where(sel, np.clip(rim, 0, 1), edge)
        tone = np.where(sel, b_tone[i], tone)
    disp *= np.where(S < 0.5, np.clip(np.sin(math.pi * S) * 1.8, 0.3, 1.0), 0.75 + 0.25 * np.cos(math.pi * (S - 0.5)))

    # the bract tips stand proud of the profile: scale radially so the widest width across them is the
    # caliber; heights, stem and the relief of each bract relative to the head stay as drawn
    rel = _profile(S, base_frac, widest, top_frac) * (1.0 + disp)
    w_rel, span = widest_width(np.stack([rel * np.cos(PHI), rel * np.sin(PHI)], axis=-1).reshape(-1, 2))
    r = shape.diameter / w_rel * rel
    x = r * np.cos(PHI)
    y = r * np.sin(PHI)
    z = z0 + H * S
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    def idx(i, j):
        return i * n_phi + (j % n_phi)

    faces = []
    for i in range(n_s - 1):
        for j in range(n_phi):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            faces += [[a, b, c], [a, c, d]]
    # tip cap
    tip = len(verts)
    verts = np.vstack([verts, [0.0, 0.0, z0 + H * 1.01]])
    for j in range(n_phi):
        faces.append([idx(n_s - 1, j), idx(n_s - 1, j + 1), tip])

    # stem: short cylinder below the receptacle, with a flat (cut) end
    rs = shape.stem_diam / 2.0
    n_st = 18
    ang = np.linspace(0, 2 * math.pi, n_st, endpoint=False)
    ring_top = len(verts)
    zt = z0 + 0.01 * H
    verts = np.vstack([verts, np.stack([rs * np.cos(ang), rs * np.sin(ang), np.full(n_st, zt)], 1)])
    ring_bot = len(verts)
    verts = np.vstack([verts, np.stack([rs * 0.95 * np.cos(ang), rs * 0.95 * np.sin(ang), np.zeros(n_st)], 1)])
    cut = len(verts)
    verts = np.vstack([verts, [0.0, 0.0, 0.0]])
    for j in range(n_st):
        a, b = ring_top + j, ring_top + (j + 1) % n_st
        c, d = ring_bot + (j + 1) % n_st, ring_bot + j
        faces += [[a, d, c], [a, c, b], [d, cut, c]]
    # receptacle underside: close the head bottom onto the stem top ring
    base_c = len(verts)
    verts = np.vstack([verts, [0.0, 0.0, z0]])
    for j in range(n_phi):
        faces.append([idx(0, j + 1), idx(0, j), base_c])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=False)
    mesh.fix_normals()

    # colours: Blanca-de-Tudela-like green; each bract its own tone, paler in the middle, a dark
    # bronze/purple rim at its tip, dark crevices where the next bract emerges; pale cut stem
    hue = rng.uniform(-1, 1)
    base_green = np.array([0.34, 0.45, 0.22]) + 0.03 * hue * np.array([1.0, 0.4, -0.5])
    pale = np.array([0.58, 0.66, 0.40])
    rim_col = np.array([0.15, 0.15, 0.09]) + rng.uniform(0, 0.08) * np.array([0.7, -0.2, 0.6])
    e = edge.reshape(-1)[:, None]
    tn = tone.reshape(-1)[:, None]
    d = disp.reshape(-1)[:, None]
    c_head = base_green[None] * (1 + 0.10 * tn)
    c_head = c_head * (1 - 0.30 * (1 - np.clip(d / 0.05, 0, 1)))  # crevices
    c_head = c_head * (1 - e) + rim_col[None] * e
    c_head = c_head + 0.18 * (pale[None] - c_head) * np.clip(d / 0.12, 0, 1) * (1 - e)
    n_head = n_s * n_phi
    cols = np.zeros((len(verts), 3))
    cols[:n_head] = c_head
    cols[n_head] = rim_col
    cols[n_head + 1 :] = np.array([0.66, 0.70, 0.48])  # stem / cut
    cols = np.clip(cols * rng.uniform(0.92, 1.08), 0, 1)
    mesh.visual.vertex_colors = np.concatenate(
        [(cols * 255).astype(np.uint8), np.full((len(verts), 1), 255, np.uint8)], 1
    )

    # collision: convex hull of a decimated point set (head + stem) plus the head-grid pair spanning the
    # widest width, which decimation could drop; the hull's widest width is then the caliber too
    hull = trimesh.convex.convex_hull(np.vstack([verts[::3], verts[list(span)]]))
    return mesh, hull


def sample_shapes(
    n: int,
    seed: int,
    d_mean: float,
    d_sd: float,
    d_min: float,
    d_max: float,
    h_ratio: tuple[float, float],
    stem_len: tuple[float, float],
    stem_ratio: tuple[float, float],
) -> list[ArtichokeShape]:
    """Draw `n` head shapes from a truncated-normal caliber distribution."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        d = rng.normal(d_mean, d_sd)
        if not d_min <= d <= d_max:
            continue
        out.append(
            ArtichokeShape(
                diameter=float(d),
                height=float(d * rng.uniform(*h_ratio)),
                stem_len=float(rng.uniform(*stem_len)),
                stem_diam=float(d * rng.uniform(*stem_ratio)),
                n_bracts=int(rng.integers(46, 60)),
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        )
    return out


_N_S, _N_PHI = 64, 96
_TEX_ROWS_EXTRA = 2


def _textured(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MuJoCo has no vertex colours: bake them into a texture laid out like the head grid.

    Head grid vertex (i, j) of ``make_artichoke`` samples texel (i, j); the seam column is
    duplicated so the last strip does not interpolate across the whole texture; the tip and
    the stem (one colour each) get their own texture rows. Vertex positions are unchanged.
    Returns (vertices, faces, texcoords, RGB image of shape (rows, cols, 3)).
    """
    v, f, col = arrays["vert"], arrays["face"].copy(), arrays["color"]
    n_head = _N_S * _N_PHI
    rows, cols = _N_S + _TEX_ROWS_EXTRA, _N_PHI + 1
    img = np.empty((rows, cols, 3), dtype=np.uint8)
    img[:_N_S, :_N_PHI] = col[:n_head].reshape(_N_S, _N_PHI, 3)
    img[:_N_S, _N_PHI] = img[:_N_S, 0]
    img[_N_S] = col[n_head]  # tip (bract rim colour)
    img[_N_S + 1] = col[n_head + 1]  # stem and cut
    # seam duplicates: column 0 again, at u of the extra texture column
    seam = np.arange(_N_S) * _N_PHI
    v2 = np.vstack([v, v[seam]])
    is_last = np.zeros(len(v2), dtype=bool)
    is_last[(np.arange(_N_S) * _N_PHI + _N_PHI - 1)] = True
    wraps = is_last[f].any(axis=1)
    remap = np.arange(len(v2))
    remap[seam] = len(v) + np.arange(_N_S)
    f[wraps] = np.where(np.isin(f[wraps], seam), remap[f[wraps]], f[wraps])
    uv = np.empty((len(v2), 2))
    i, j = np.divmod(np.arange(n_head), _N_PHI)
    uv[:n_head, 0] = (j + 0.5) / cols
    uv[:n_head, 1] = (i + 0.5) / rows
    uv[n_head] = (0.5, (_N_S + 0.5) / rows)
    uv[n_head + 1 : len(v)] = (0.5, (_N_S + 1.5) / rows)
    uv[len(v) :, 0] = (_N_PHI + 0.5) / cols
    uv[len(v) :, 1] = (np.arange(_N_S) + 0.5) / rows
    return v2, f, uv, img


def artichoke_parameters(shape: ArtichokeShape, mass: float, friction: float) -> dict:
    return {"shape": asdict(shape), "mass": mass, "friction": friction}


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None = None) -> None:
    # MuJoCo stores mesh coordinates as float32. Nine digits preserve those exact values.
    with path.open("w") as out:
        np.savetxt(out, np.asarray(vertices, dtype=np.float32), fmt="v %.9g %.9g %.9g")
        if uv is not None:
            # MuJoCo's OBJ reader converts v to 1-v; undo it in the portable file.
            obj_uv = np.asarray(uv, dtype=np.float64).copy()
            obj_uv[:, 1] = 1.0 - obj_uv[:, 1]
            np.savetxt(out, obj_uv, fmt="vt %.17g %.17g")
            for a, b, c in faces + 1:
                out.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        else:
            np.savetxt(out, faces + 1, fmt="f %d %d %d")


def write_reference_visual(vis: trimesh.Trimesh, directory: Path) -> None:
    """Write the plain look (``make_artichoke``'s own mesh and colours).

    It is no longer the shipped appearance, but the head's sleep length is defined with it.
    """
    from PIL import Image

    arrays = {
        "vert": np.asarray(vis.vertices),
        "face": np.asarray(vis.faces),
        "color": np.asarray(vis.visual.vertex_colors)[:, :3],
    }
    v, f, uv, img = _textured(arrays)
    _write_obj(directory / "visual.obj", v, f, uv)
    Image.fromarray(img).save(directory / "texture.png")


def _sleep_length(model_xml: Path) -> float:
    """MuJoCo's rotational ``dof_length`` of the free head, as compiled from ``model_xml``."""
    import mujoco

    return float(mujoco.MjModel.from_xml_path(str(model_xml)).dof_length[3])


def build_artichoke_asset(shape: ArtichokeShape, mass: float, friction: float, directory: Path) -> None:
    """Write a portable MJCF object, separate visual/collision meshes, RGB texture and ``physics.json``.

    Body origin is the stem-cut frame used by process logic; no recentering or rescaling.

    MuJoCo derives a body's ``dof_length`` (the length scale of its sleep test) from all its geoms,
    non-colliding ones included, so the appearance would change the dynamics. It is therefore
    measured once with the reference look, stored in ``physics.json`` and pinned by the scene
    builder; the shipped appearance (``artichoke_visual``) is then free to change.
    """
    from deploybench.tasks.artichoke.assets.artichoke_visual import write_visual

    directory.mkdir(parents=True, exist_ok=True)
    vis, hull = make_artichoke(shape, n_s=_N_S, n_phi=_N_PHI)
    write_reference_visual(vis, directory)
    _write_obj(directory / "collision.obj", np.asarray(hull.vertices), np.asarray(hull.faces))
    (directory / "model.xml").write_text(f'''<mujoco model="artichoke">
  <compiler meshdir="." texturedir="."/>
  <asset>
    <texture name="tex" type="2d" file="texture.png"/>
    <material name="mat" texture="tex" specular="0.15" shininess="0.2"/>
    <mesh name="vis" file="visual.obj" inertia="shell"/>
    <mesh name="hull" file="collision.obj"/>
  </asset>
  <worldbody>
    <body name="body">
      <freejoint name="free"/>
      <geom name="collision" type="mesh" mesh="hull" mass="{mass:.17g}" friction="{friction:.17g} 0.005 0.0001" group="3" rgba="0.35 0.50 0.25 1"/>
      <geom name="visual" type="mesh" mesh="vis" material="mat" contype="0" conaffinity="0" density="0" group="2"/>
    </body>
  </worldbody>
</mujoco>
''')
    physics = {"sleep_length": _sleep_length(directory / "model.xml")}
    (directory / "physics.json").write_text(json.dumps(physics, indent=2) + "\n")
    write_visual(shape, directory)


def artichoke_asset(
    shape: ArtichokeShape,
    mass: float,
    friction: float,
    *,
    model_dir: str = "objects/artichoke/v0",
) -> Path:
    parameters = artichoke_parameters(shape, mass, friction)
    relative = f"{model_dir}/{parameter_key(parameters)}"
    return resolve_model(relative, parameters, lambda d: build_artichoke_asset(shape, mass, friction, d))
