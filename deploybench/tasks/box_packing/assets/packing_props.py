"""Clutter around the packing bench of ``BoxPacking-v0`` (visual only, part of the bench model).

What the station in the clips has besides the boxes and the carton, drawn generically by code (artistic, not
measured; no brand, text, logo or character): a hand tape dispenser lying on its side (a roll of tape on an
orange hub, a steel side plate, a blue handle and blade guard), a sheet of red labels, a red and white label roll
on its cardboard core, a blue desk fan at the right edge, a printed cardboard sheet and an instruction sheet,
spare cartons taped shut and stacked on the floor behind the bench (right), and a light aluminium shelf frame
bolted to the far edge of the bench (two posts on base plates, a top rail, a shelf board on two brackets) with
slotted blue totes, packing supplies, kraft blanks and a fluorescent tube in its fitting.

No part is a bare box or cylinder: edges are eased, rims chamfered, rolls and totes hollow
(``packing_mesh``); the flat sheets are quads with their artwork. Every geom is visual only
(``contype = conaffinity = 0``, massless): nothing here collides or changes the dynamics. Everything on the
bench lies in its far strip and outer corners, away from the supplies and the carton where the arms work
(``tests/integration/test_visual_independence_box.py`` checks the clearance over an expert run), and no prop
runs through another, through the bench or through the hall (``tests/integration/test_box_packing_layout.py``;
geom names read ``<thing>-<part>``). Frame: the station frame (``+x`` towards the bench, the bench top at
``z = 0``, the floor at ``-height``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deploybench.tasks.box_packing.assets import packing_mesh as pm
from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures import surfaces

PX = 512
VISUAL = pm.VISUAL
KRAFT_TILE = 0.5  # m of board per repeat of the kraft texture on the spare cartons
TAPE_T = 0.0003  # m, how far the tape on a spare carton stands proud of the board
SHEET = 0.0008  # m, the highest of the flat sheets lies this far above the bench top


def _quat_z(yaw: float) -> str:
    return f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"


def write_quad(path: Path, half_x: float, half_y: float) -> None:
    """A flat quad facing +z, image up = +x and image right = -y (as seen from the robot), UV 0..1."""
    lines = [
        f"v {-half_x:.5f} {half_y:.5f} 0", f"v {-half_x:.5f} {-half_y:.5f} 0",
        f"v {half_x:.5f} {-half_y:.5f} 0", f"v {half_x:.5f} {half_y:.5f} 0",
        "vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "f 1/1 2/2 3/3", "f 1/1 3/3 4/4",
    ]  # fmt: skip
    path.write_text("\n".join(lines) + "\n")


def write_disc(path: Path, radius: float, n: int = 48) -> None:
    """A flat disc facing +z, the image mapped across it (image up = +x, right = -y)."""
    lines = ["v 0 0 0", "vt 0.5 0.5"]
    for k in range(n):
        a = 2 * math.pi * k / n
        x, y = radius * math.cos(a), radius * math.sin(a)
        lines += [f"v {x:.5f} {y:.5f} 0", f"vt {0.5 - 0.5 * y / radius:.5f} {0.5 + 0.5 * x / radius:.5f}"]
    for k in range(n):
        a, b = 2 + k, 2 + (k + 1) % n
        lines.append(f"f 1/1 {a}/{a} {b}/{b}")
    path.write_text("\n".join(lines) + "\n")


def _label_sheet(seed: int) -> np.ndarray:
    """A sheet of red labels: 2 x 4 die-cut labels, each with a generic white emblem and bars (no text)."""
    rng = np.random.default_rng(seed)
    w, h = 140.0, 200.0  # mm: image up along the sheet's length
    f = paint.Face(w, h, (236, 234, 228), PX)
    f.rect(4, 4, w - 4, h - 4, fill=(206, 30, 48))
    for r in range(4):
        for c in range(2):
            u0, v0 = 8 + c * 64, 8 + r * 47
            f.rounded(u0, v0, u0 + 60, v0 + 43, 3, outline=(244, 214, 214), width=3)
            f.ellipse(u0 + 23, v0 + 7, u0 + 37, v0 + 21, outline=(250, 246, 246), width=4)
            f.polygon([(u0 + 26, v0 + 17), (u0 + 34, v0 + 17), (u0 + 30, v0 + 10)], fill=(250, 246, 246))
            f.rect(u0 + 12, v0 + 26, u0 + 48, v0 + 29, fill=(250, 246, 246))
            f.rect(u0 + 17, v0 + 32, u0 + 43, v0 + 34, fill=(246, 220, 220))
    arr = f.array() * (1 + 0.03 * paint.noise(rng, (PX, PX), (6, 6)))[..., None]
    return np.clip(arr, 0, 1)


def stock_label() -> np.ndarray:
    """Die-cut stock label for the shelf baskets and the sealed cartons. No source text or codes."""
    f = paint.Face(100, 64, (237, 236, 226), PX)
    ink = (33, 37, 45)
    f.rect(4, 4, 96, 17, fill=ink)
    for x in (8, 20, 32, 44):
        f.rect(x, 8, x + 9, 12, fill=(220, 220, 210))
    f.rect(5, 21, 26, 41, outline=ink, width=4)
    for x in (11, 20):
        f.rect(x - 1, 28, x + 1, 37, fill=ink)
        f.polygon([(x - 4, 29), (x, 23), (x + 4, 29)], ink)
    for k, end in enumerate((89, 65, 77, 52)):
        f.rect(31, 22 + 5 * k, end, 24 + 5 * k, fill=ink)
    rng = np.random.default_rng(39)
    x = 6
    while x < 93:
        w = int(rng.integers(1, 4))
        f.rect(x, 46, x + w, 59, fill=ink)
        x += w + int(rng.integers(1, 4))
    return f.array()


def stock_card(width: float) -> pm.Solid:
    """Thin adhesive label centred at the origin, readable from either x direction."""
    size = (0.0006, width, 0.64 * width)
    tiles = {(i, sign): ((0, 0, 1, 1), 2 if i == 0 else None, 1) for i in range(3) for sign in (-1, 1)}
    return pm.Solid().add(pm.rounded_box(size, 0.0002, 1), uv=pm.atlas_uv(size, tiles))


def _printed_board(seed: int) -> np.ndarray:
    """Laminated pictorial work instruction. Stack, lower into carton, tape shut."""
    rng = np.random.default_rng(seed)
    f = paint.Face(440, 160, (224, 222, 206), PX)
    ink, green = (45, 51, 60), (69, 160, 72)
    f.rect(0, 96, 440, 114, fill=(190, 44, 36))
    for i, u in enumerate((16, 162, 308)):
        f.rect(u, 11, u + 114, 88, fill=(196, 205, 206))
        if i:
            f.rect(u + 9, 18, u + 105, 82, fill=(128, 91, 60))
            f.rect(u + 13, 22, u + 101, 78, fill=(183, 144, 94))
        if i < 2:
            for k in range(6):
                x = u + 16 + k * 14
                f.rect(x, 25, x + 11, 67, fill=ink)
                f.rect(x, 67, x + 11, 74, fill=green)
        else:
            f.rect(u + 49, 18, u + 65, 82, fill=(223, 190, 123))
            f.rect(u + 72, 28, u + 94, 45, fill=(244, 244, 238))
        if i < 2:
            f.polygon([(u + 120, 39), (u + 140, 50), (u + 120, 61)], ink)
        for k in range(3):
            f.rect(u, 122 + k * 8, u + float(rng.uniform(60, 112)), 125 + k * 8, fill=ink)
    arr = f.array()
    arr[:, :14] = arr[:, :14] * 0.25 + np.array((0.95, 0.80, 0.20)) * 0.75
    arr[-12:, 30:170] = arr[-12:, 30:170] * 0.35 + np.array((0.95, 0.82, 0.24)) * 0.65
    return arr


def _instructions(seed: int) -> np.ndarray:
    """An instruction sheet: white, a title bar, a box diagram and lines of text bars (abstract)."""
    rng = np.random.default_rng(seed)
    w, h = 210.0, 297.0
    f = paint.Face(w, h, (242, 242, 238), PX)
    f.rect(14, 14, w - 14, 30, fill=(40, 40, 44))
    f.rect(14, 40, 100, 120, outline=(40, 40, 44), width=3)
    f.polygon([(30, 100), (60, 60), (90, 100)], fill=(200, 60, 50))
    for k in range(9):
        f.rect(110, 44 + 8 * k, 110 + float(rng.uniform(40, 86)), 48 + 8 * k, fill=(80, 80, 84))
    for k in range(18):
        f.rect(14, 132 + 8.5 * k, 14 + float(rng.uniform(100, 180)), 136 + 8.5 * k, fill=(90, 90, 94))
    arr = f.array() * (1 + 0.02 * paint.noise(rng, (PX, PX), (4, 4)))[..., None]
    return np.clip(arr, 0, 1)


def _fan_face(seed: int) -> np.ndarray:
    """The front of a desk fan seen through its guard: white blades, a hub, guard rings and spokes."""
    del seed
    f = paint.Face(220.0, 220.0, (24, 60, 130), PX)  # dark blue inside of the housing
    c = 110.0
    for k in range(5):  # blades
        a = 2 * math.pi * k / 5
        pts = []
        for t in np.linspace(-0.32, 0.32, 9):
            pts.append((c + 92 * math.cos(a + t), c + 92 * math.sin(a + t)))
        for t in np.linspace(0.25, -0.35, 7):
            pts.append((c + 22 * math.cos(a + t * 2), c + 22 * math.sin(a + t * 2)))
        f.polygon(pts, fill=(226, 232, 238))
    f.ellipse(c - 22, c - 22, c + 22, c + 22, fill=(236, 240, 244))
    for r in (40, 64, 88, 106):  # guard rings
        f.ellipse(c - r, c - r, c + r, c + r, outline=(240, 242, 246), width=5)
    for k in range(36):  # guard spokes
        a = 2 * math.pi * k / 36
        f.line([(c + 24 * math.cos(a), c + 24 * math.sin(a)), (c + 108 * math.cos(a + 0.26), c + 108 * math.sin(a + 0.26))],
               (236, 238, 242), 1.6)  # fmt: skip
    f.ellipse(c - 14, c - 14, c + 14, c + 14, fill=(30, 90, 190))  # badge on the hub (blank)
    return f.array()


def props_assets(asset_dir: Path) -> list[str]:
    """Write the props' textures and flat meshes; return their ``<asset>`` lines (materials included)."""
    images = {
        "label_sheet": _label_sheet(91),
        "stock": stock_label(),
        "printed_board": _printed_board(92),
        "instructions": _instructions(93),
        "fan_face": _fan_face(94),
        "spare_side": paint.kraft(96, PX),
    }
    for key, img in images.items():
        surfaces.save_map(asset_dir / f"tex_{key}.png", img)
    write_quad(asset_dir / "quad_label.obj", 0.100, 0.070)
    write_quad(asset_dir / "quad_board.obj", 0.080, 0.220)
    write_quad(asset_dir / "quad_a4.obj", 0.1485, 0.105)
    write_disc(asset_dir / "disc_fan.obj", FAN_FACE_R)
    lines = [
        '<mesh name="quad_label" file="quad_label.obj" inertia="shell"/>',
        '<mesh name="quad_board" file="quad_board.obj" inertia="shell"/>',
        '<mesh name="quad_a4" file="quad_a4.obj" inertia="shell"/>',
        '<mesh name="disc_fan" file="disc_fan.obj" inertia="shell"/>',
    ]
    for key, spec, shine in (
        ("label_sheet", 0.45, 0.5),
        ("stock", 0.1, 0.2),
        ("printed_board", 0.15, 0.2),
        ("instructions", 0.05, 0.1),
        ("fan_face", 0.3, 0.4),
        ("spare_side", 0.05, 0.1),
    ):
        lines += [
            f'<texture name="t_{key}" type="2d" file="tex_{key}.png"/>',
            f'<material name="{key}" texture="t_{key}" specular="{spec}" shininess="{shine}"/>',
        ]
    lines += [
        '<material name="tape_grey" rgba="0.56 0.55 0.52 1" specular="0.5" shininess="0.6"/>',
        '<material name="tape_brown" rgba="0.60 0.43 0.22 1" specular="0.45" shininess="0.5"/>',
        '<material name="tape_core" rgba="0.50 0.40 0.28 1" specular="0.05" shininess="0.1"/>',
        '<material name="orange" rgba="0.98 0.42 0.08 1" specular="0.5" shininess="0.5"/>',
        '<material name="blue_plastic" rgba="0.10 0.34 0.86 1" specular="0.5" shininess="0.5"/>',
        '<material name="red_roll" rgba="0.82 0.10 0.16 1" specular="0.35" shininess="0.4"/>',
        '<material name="white" rgba="0.94 0.94 0.92 1" specular="0.3" shininess="0.3"/>',
        '<material name="alu" rgba="0.70 0.72 0.74 1" specular="0.8" shininess="0.7"/>',
        '<material name="shelf" rgba="0.86 0.86 0.84 1" specular="0.2" shininess="0.2"/>',
        '<material name="tote" rgba="0.10 0.36 0.82 1" specular="0.4" shininess="0.4"/>',
        '<material name="tube" rgba="1 1 1 1" emission="1.6" specular="0" shininess="0"/>',
    ]
    return lines


FAN_FACE_R = 0.082  # m, the fan's guard as drawn on its face disc
TOTE = (0.12, 0.16, 0.09)  # m, a shelf tote (x, y, z) over its rim


def tote(size: tuple[float, float, float] = TOTE, wall: float = 0.004, *, slotted: bool = False) -> pm.Solid:
    """Open bin on z = 0, with a raised rim and optionally two rows of slots in the long walls."""
    w, d, h = size
    rim = 0.004  # the rim stands this far out from the walls
    bw, bd = w - 2 * rim, d - 2 * rim  # the body under the rim
    s = pm.Solid()
    s.add(pm.rounded_box((bw, bd, wall), 0.001), (0, 0, wall / 2))
    for sx in (-1, 1):
        x = sx * (bw - wall) / 2
        if slotted:
            for z in (0.009, h / 2, h - 0.009):
                s.add(pm.rounded_box((wall, bd, 0.018), 0.001, 1), (x, 0, z))
            for y in np.linspace(-bd / 2 + wall, bd / 2 - wall, 13):
                s.add(pm.rounded_box((wall, wall, h - 0.020), 0.001, 1), (x, y, h / 2))
        else:
            s.add(pm.rounded_box((wall, bd, h), 0.0015), (x, 0, h / 2))
        s.add(pm.rounded_box((2 * rim, d, 2 * rim), 0.002), (sx * (w / 2 - rim), 0, h - rim))
    for sy in (-1, 1):
        s.add(pm.rounded_box((bw, wall, h), 0.0015), (0, sy * (bd - wall) / 2, h / 2))
        s.add(pm.rounded_box((w, 2 * rim, 2 * rim), 0.002), (0, sy * (d / 2 - rim), h - rim))
    return s


def closed_carton(size: tuple[float, float, float], tile: float) -> tuple[pm.Solid, pm.Solid]:
    """A carton taped shut, centred at the origin: the kraft body with eased edges, and the tape over the seam of
    its top flaps and 60 mm down both ends (a separate part: its own material)."""
    w, d, h = size
    body = pm.Solid().add(pm.rounded_box(size, 0.004), uv=pm.tile_uv(tile))
    t, tw = TAPE_T, min(0.048, d * 0.35)
    tape = pm.Solid().add(pm.rounded_box((w + 2 * t, tw, 2 * t), 0.0004, 1), (0, 0, h / 2))
    for e in (-1, 1):
        tape.add(pm.rounded_box((2 * t, tw, 0.06), 0.0004, 1), (e * w / 2, 0, h / 2 - 0.03))
    return body, tape


def props(d: pm.Drawn, front: float, depth: float, width: float, height: float) -> None:
    """Draw the props into ``d`` (station frame) for a bench top ``front``..``front + depth`` long, ``width`` wide."""
    far = front + depth

    def flat(name: str, mesh: str, x: float, y: float, z: float, yaw_deg: float) -> None:
        d.raw(
            f'<geom name="{name}" type="mesh" mesh="{mesh}" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'quat="{_quat_z(math.radians(yaw_deg))}" material="{name.split("-")[0]}" {VISUAL}/>'
        )

    # --- hand tape dispenser lying on its side beyond the left supply, its handle away from the robot: a steel
    # side plate on the bench, on it the roll on its orange hub, the handle and the blade guard
    origin, turn = np.array([far - 0.19, 0.39, 0.0]), pm.rot_z(math.radians(155))

    def gun(solid: pm.Solid, shape: pm.Shape, u: float, v: float, z: float) -> None:
        solid.add(shape, origin + turn @ (u, v, z), turn)

    plate_t = 0.002
    plate, body, hub, roll, core = pm.Solid(), pm.Solid(), pm.Solid(), pm.Solid(), pm.Solid()
    gun(plate, pm.rounded_box((0.235, 0.060, plate_t), 0.0009, 1), -0.045, 0, 0.0005 + plate_t / 2)
    gun(plate, pm.rounded_box((0.003, 0.070, 0.012), 0.0005, 1), 0.0785, 0, 0.022)  # the blade
    z0 = 0.0005 + plate_t  # what stands on the plate
    gun(roll, pm.tube(0.050, 0.0385, 0.048, 40, 0.0012), 0, 0, z0 + 0.024)
    gun(core, pm.tube(0.0385, 0.0362, 0.049, 40), 0, 0, z0 + 0.0245)
    gun(hub, pm.tube(0.0362, 0.013, 0.050, 40, 0.002), 0, 0, z0 + 0.025)
    gun(hub, pm.rounded_box((0.050, 0.038, 0.034), 0.010), -0.140, 0, z0 + 0.017)  # the grip's sleeve
    gun(body, pm.cylinder(0.013, 0.052, 24, 0.002), 0, 0, z0 + 0.026)  # the axle
    gun(body, pm.rounded_box((0.105, 0.034, 0.030), 0.010), -0.1075, 0, z0 + 0.015)  # handle
    gun(body, pm.rounded_box((0.022, 0.085, 0.030), 0.004), 0.066, 0, z0 + 0.015)  # blade guard
    # Bridge over the reel, contrasting side cheek and pivot.
    gun(hub, pm.rounded_box((0.105, 0.024, 0.004), 0.0015), 0.022, 0, z0 + 0.054)
    gun(hub, pm.rounded_box((0.016, 0.024, 0.024), 0.002), 0.066, 0, z0 + 0.042)
    gun(plate, pm.cylinder(0.008, 0.003, 16, 0.0008), 0, 0, z0 + 0.0575)
    for name, solid, material in (
        ("tape-plate", plate, "alu"),
        ("tape-roll", roll, "tape_grey"),
        ("tape-core", core, "tape_core"),
        ("tape-hub", hub, "orange"),
        ("tape-body", body, "blue_plastic"),
    ):
        d.part(name, solid, material)

    # --- flat sheets: red labels in the far-left corner, the printed board along the far edge, instructions
    flat("label_sheet-sheet", "quad_label", far - 0.17, 0.53, 0.0006, 14)
    flat("printed_board-sheet", "quad_board", far - 0.085, 0.04, 0.0004, -2)
    flat("instructions-sheet", "quad_a4", far - 0.12, -0.25, SHEET, 84)

    # --- a red and white label roll on its cardboard core, lying along y on the instruction sheet
    rx, ry, r = far - 0.06, -0.33, 0.034
    rz = SHEET + 0.0007 + r
    red = pm.Solid().add(pm.tube(r, 0.0195, 0.130, 40, 0.0008), (rx, ry + 0.02, rz), "y")
    white = pm.Solid().add(pm.tube(r, 0.0195, 0.040, 40, 0.0008), (rx, ry - 0.065, rz), "y")
    for k in range(4):  # the die-cut lines between labels
        white.add(pm.tube(r + 0.0003, r - 0.0005, 0.0016, 40), (rx, ry - 0.025 + 0.042 * k, rz), "y")
    roll_core = pm.Solid().add(pm.tube(0.0195, 0.0170, 0.174, 32), (rx, ry, rz), "y")
    d.part("roll-red", red, "red_roll")
    d.part("roll-white", white, "white")
    d.part("roll-core", roll_core, "tape_core")

    # --- a blue desk fan near the right edge, facing the robot and a little towards the middle: a base, a neck,
    # the motor shell, a white guard rim and the guard with the blades behind it (a painted disc)
    fx, fy, fyaw = far - 0.13, -width / 2 + 0.11, math.radians(-20)
    hz = 0.145  # height of the fan's axis
    face_dir = np.array([-math.cos(fyaw), -math.sin(fyaw), 0.0])
    housing = np.array([fx, fy, hz])
    along = pm.rot_z(fyaw) @ pm.rot_y(-math.pi / 2)  # a shape's own z onto the facing direction
    shell = pm.Solid()
    shell.add(pm.rounded_box((0.120, 0.100, 0.026), 0.010), (fx, fy, 0.0005 + 0.013), pm.rot_z(fyaw))
    shell.add(pm.cylinder(0.014, 0.060, 20, 0.002), (fx, fy, 0.056))
    shell.add(pm.cylinder(0.086, 0.034, 40, 0.012), housing - face_dir * 0.014, along)
    shell.add(pm.cylinder(0.036, 0.030, 28, 0.008), housing - face_dir * 0.042, along)  # the motor
    rim = pm.Solid().add(pm.tube(0.091, FAN_FACE_R, 0.030, 40, 0.003), housing + face_dir * 0.016, along)
    d.part("fan-shell", shell, "blue_plastic")
    d.part("fan-rim", rim, "white")
    qh = _quat_mul(_quat_wxyz_z(fyaw), (math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0))
    at = " ".join(f"{v:.4f}" for v in housing + face_dir * 0.0185)
    quat = " ".join(f"{v:.4f}" for v in qh)
    d.raw(f'<geom name="fan-face" type="mesh" mesh="disc_fan" pos="{at}" quat="{quat}" material="fan_face" {VISUAL}/>')

    # --- spare cartons, taped shut, stacked on the floor behind the right of the bench
    z0 = -height
    d.mesh("spare_label", stock_card(0.145))
    sizes = {}
    for k, (dx, dy, hh, yaw_k) in enumerate(
        ((0.0, 0.0, 0.15, 0.0), (0.01, 0.015, 0.15, 3.0), (-0.02, -0.01, 0.13, -4.0))
    ):
        size = (0.48, 0.34, 2 * hh)
        if size not in sizes:
            body_solid, tape_solid = closed_carton(size, KRAFT_TILE)
            sizes[size] = (d.mesh(f"spare_{len(sizes)}", body_solid), d.mesh(f"spare_tape_{len(sizes)}", tape_solid))
        at_k = (far + 0.30 + dx, -width / 2 + 0.12 + dy, z0 + hh)
        d.geom(f"spare{k}-box", sizes[size][0], "spare_side", at_k, math.radians(90 + yaw_k))
        d.geom(f"spare{k}-tape", sizes[size][1], "tape_brown", at_k, math.radians(90 + yaw_k))
        yaw = math.radians(90 + yaw_k)
        offset = pm.rot_z(yaw) @ (-0.10, -size[1] / 2 - 0.0003, 0.04)
        d.geom(f"spare{k}-label", "spare_label", "stock", at_k + offset, yaw - math.pi / 2)
        z0 += 2 * hh + 1.5 * TAPE_T  # the next carton rests on this one's tape

    # --- a light aluminium shelf frame bolted to the far edge of the bench: two posts on base plates, a top
    # rail between them, a shelf board on two brackets with a lip, open totes, a fluorescent tube in its fitting
    sx, top_z, shelf_z, post_y, post = far - 0.02, 0.74, 0.46, width / 2 - 0.03, 0.030
    inner = post_y - post / 2  # half of the clear width between the posts
    plate_t = 0.004
    upright = pm.Solid().add(
        pm.rounded_box((post, post, top_z + post / 2 - plate_t), 0.003), (0, 0, (top_z + post / 2 + plate_t) / 2)
    )
    foot = pm.Solid().add(pm.rounded_box((0.040, 0.060, plate_t), 0.0015, 1), (0, 0, plate_t / 2))
    for sy in (-1, 1):
        foot.add(pm.cylinder(0.004, 0.003, 12, 0.0008), (0, sy * 0.022, plate_t + 0.0015))  # bolt heads
    bracket = pm.Solid().add(
        pm.prism(np.array([(-post / 2, 0.0), (-post / 2, -0.10), (0.12, 0.0)]), 0.003),
        rot=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    )
    d.mesh("shelf_upright", upright)
    d.mesh("shelf_foot", foot)
    d.mesh("shelf_bracket", bracket)
    board_t = 0.016
    for k, sy in enumerate((1, -1)):
        d.geom(f"shelf-upright{k}", "shelf_upright", "alu", (sx, sy * post_y, 0))
        d.geom(f"shelf-foot{k}", "shelf_foot", "alu", (sx, sy * post_y, 0))
        d.geom(f"shelf-bracket{k}", "shelf_bracket", "alu", (sx, sy * (inner - 0.0015), shelf_z - board_t / 2))
    board_w = 2 * (inner - 0.0005)  # across both brackets, just clear of the posts
    d.part("shelf-rail", pm.Solid().add(pm.rounded_box((post, 2 * inner, post), 0.003), (sx, 0, top_z)), "alu")
    d.part(
        "shelf-board",
        pm.Solid().add(pm.rounded_box((0.150, board_w, board_t), 0.003), (sx + 0.05, 0, shelf_z)),
        "shelf",
    )
    d.part(
        "shelf-lip",
        pm.Solid().add(pm.rounded_box((0.006, board_w, 0.030), 0.002), (sx - 0.028, 0, shelf_z + 0.007)),
        "alu",
    )
    lamp_half = inner - 0.08
    fitting = pm.Solid().add(pm.rounded_box((0.050, 2 * lamp_half, 0.020), 0.004), (sx, 0, top_z - post / 2 - 0.010))
    sockets = pm.Solid()
    for sy in (-1, 1):
        sockets.add(
            pm.rounded_box((0.022, 0.012, 0.024), 0.003), (sx, sy * (lamp_half - 0.010), top_z - post / 2 - 0.030)
        )
    d.part("shelf-fitting", fitting, "alu")
    d.part("shelf-sockets", sockets, "white")
    d.part(
        "shelf-tube",
        pm.Solid().add(pm.cylinder(0.011, 2 * (lamp_half - 0.016), 20, 0.002), (sx, 0, top_z - post / 2 - 0.033), "y"),
        "tube",
    )
    # Open lattice baskets, paper labels and small rolls of packing supplies on cores.
    d.mesh("tote", tote(slotted=True))
    d.mesh("tote_card", stock_card(0.074))
    d.mesh("refill", pm.Solid().add(pm.tube(0.032, 0.019, 0.094, 32, 0.001)))
    d.mesh("liner", pm.Solid().add(pm.tube(0.019, 0.017, 0.096, 32)))
    supplies = (("red_roll", "white"), ("tape_brown",), (), ("white",), ("tape_grey", "red_roll"))
    for k, ty_k in enumerate((-0.48, -0.30, 0.14, 0.32, 0.50)):
        at_k = np.array((sx + 0.05, ty_k, shelf_z + board_t / 2))
        d.geom(f"tote{k}-bin", "tote", "tote", at_k)
        for sign in (-1, 1):
            at = at_k + (sign * (TOTE[0] / 2 - 0.0037), 0, 0.046)
            d.geom(f"tote{k}-card{sign}", "tote_card", "stock", at)
        for j, material in enumerate(supplies[k]):
            centre = at_k + (0, (2 * j - 1) * 0.035, 0.004 + 0.047)
            d.geom(f"tote{k}-roll{j}", "refill", material, centre)
            d.geom(f"tote{k}-liner{j}", "liner", "tape_core", centre + (0, 0, 0.001))
    # Flat kraft blanks in the free bay, with the orientation varying slightly across the stack.
    d.mesh("blank", pm.Solid().add(pm.rounded_box((0.125, 0.23, 0.006), 0.001, 1), uv=pm.tile_uv(KRAFT_TILE)))
    for k in range(10):
        at = (sx + 0.05, -0.08 + 0.004 * math.cos(k), shelf_z + board_t / 2 + 0.003 + k * 0.006)
        d.geom(f"shelf-blank{k}", "blank", "spare_side", at, 0.04 * math.sin(k))


def _quat_wxyz_z(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _quat_mul(a, b) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )
