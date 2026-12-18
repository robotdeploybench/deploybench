"""Backdrop of the packing station: walls, steel racking with cartons and baskets (visual only).

Frame: the station frame (``+x`` towards the bench, ``z`` up, the floor at ``-floor_depth``). Everything
here is **visual only** (``contype = conaffinity = 0``): it never collides, does not change the dynamics, and
sits at least 1.5 m from the robot. It exists so that camera views have a plausible background instead of
a grey sky, as in the footage where racks, baskets and walls fill the view.

Appearance is artistic, not measured and not copied: panel walls with seams, grime and scuffs, blue and orange
steel racking, kraft cartons and blue baskets, all drawn by code from fixed seeds. No brand, text or logo.

The racking is drawn as racking is built, not as crossing slabs: posts with eased edges on anchored base plates,
a pair of beams per bay ending in connector plates on the posts, a deck per bay between the posts. The goods come
from a short list of sizes (``CARTONS``, ``BASKETS``): cartons taped shut with eased edges, open baskets with a
rim. The pallet is made of boards and blocks. No thing runs through another or through a wall
(``tests/integration/test_box_packing_layout.py``; geom names read ``<thing>-<part>``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.box_packing.assets import packing_mesh as pm
from deploybench.tasks.box_packing.assets import packing_props as props
from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures import surfaces
from deploybench.tasks.common.assets.fixtures.room import STANDARD_ROOM, RoomSpec, wall_slabs

DESIGN = "hall-3"
PX = 512
POST = 0.060  # m, square racking post
BEAM = (0.050, 0.100)  # m, a beam's depth and height
DECK_T = 0.016  # m, thickness of a shelf deck
CARTONS = ((0.30, 0.36, 0.24), (0.24, 0.30, 0.18), (0.34, 0.38, 0.28), (0.22, 0.28, 0.16))  # along, deep, high (m)
BASKETS = ((0.30, 0.38, 0.14), (0.26, 0.34, 0.14))
KRAFT_TILE, STEEL_TILE, WOOD_TILE = 0.5, 0.5, 0.4  # m per repeat of each texture


def hall_parameters(
    x_min: float = STANDARD_ROOM.x_min,
    x_max: float = STANDARD_ROOM.x_max,
    y_half: float = STANDARD_ROOM.y_half,
    floor_depth: float = 0.9,
    height: float = STANDARD_ROOM.height,
) -> dict:
    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_half": y_half,
        "floor_depth": floor_depth,
        "height": height,
        "design": DESIGN,
    }


def _panel_lower(seed: int) -> np.ndarray:
    """Blue painted wall panel tile (1 m square): seams, grime near the floor, scuffs, rust stains at the seam."""
    rng = np.random.default_rng(seed)
    s = (PX, PX)
    img = np.ones((PX, PX, 3)) * (0.21, 0.33, 0.46)
    img *= (1 + 0.06 * paint.noise(rng, s, (4, 4)) + 0.03 * paint.noise(rng, s, (60, 60)))[..., None]
    rows = np.linspace(1, 0, PX)[:, None]  # 1 at the top of the tile, 0 at the foot (the tile is repeated per metre)
    img = paint.mix(img, (0.04, 0.09, 0.2), 0.35 * paint.smooth(0.6, 1.0, paint.noise(rng, s, (6, 6)) + 0.4 * rows))
    for x in (0, PX // 2):  # vertical seams every half metre
        img[:, x : x + 3] *= 0.55
        img[:, max(x - 2, 0) : x] *= 0.85
    img = paint.mix(
        img,
        (0.35, 0.17, 0.08),
        0.35 * paint.smooth(0.5, 1.0, paint.noise(rng, s, (2, 24))) * (np.arange(PX) % (PX // 2) < 10)[None, :],
    )
    return np.clip(surfaces.scratches(rng, img, 90, 0.06), 0, 1)


def _panel_upper(seed: int) -> np.ndarray:
    """Off-white corrugated sheet wall tile (1 m square): vertical ribs, stains."""
    rng = np.random.default_rng(seed)
    s = (PX, PX)
    img = np.ones((PX, PX, 3)) * (0.80, 0.80, 0.76)
    ribs = 0.07 * np.sin(np.linspace(0, 2 * np.pi * 10, PX))[None, :]
    img *= (1 + ribs + 0.04 * paint.noise(rng, s, (3, 3)) + 0.02 * paint.noise(rng, s, (60, 60)))[..., None]
    img = paint.mix(
        img,
        (0.50, 0.46, 0.36),
        0.35 * paint.smooth(0.4, 1.0, paint.noise(rng, s, (2, 10)) + 0.5 * paint.noise(rng, s, (9, 9))),
    )
    return np.clip(img, 0, 1)


def pallet(at: tuple[float, float, float], size: float = 0.90) -> pm.Solid:
    """A wooden pallet standing at ``at``: three runners, nine blocks, three stringers and a deck of seven boards."""
    uv = pm.tile_uv(WOOD_TILE)
    s_ = pm.Solid()
    board, block, wide = 0.022, 0.078, 0.100
    rows = (-(size - wide) / 2, 0.0, (size - wide) / 2)

    def add(dims: tuple[float, float, float], x: float, y: float, z: float) -> None:
        s_.add(pm.rounded_box(dims, 0.003, 2), (at[0] + x, at[1] + y, at[2] + z), uv=uv)

    for y in rows:
        add((size, wide, board), 0, y, board / 2)  # runners along x
        for x in rows:
            add((wide, wide, block), x, y, board + block / 2)
    for x in rows:
        add((wide, size, board), x, 0, board + block + board / 2)  # stringers
    n = 7
    for k in range(n):  # deck boards along x, with gaps
        add((size, wide, board), 0, -(size - wide) / 2 + k * (size - wide) / (n - 1), 2 * board + block + board / 2)
    return s_


PALLET_H = 3 * 0.022 + 0.078  # m, height of ``pallet``


def _hall(d: pm.Drawn, p: dict) -> None:
    """Draw the hall into ``d``: wall slabs and kick strips (boxes), racking, goods and the pallet (meshes)."""
    x0, x1, yh, fd, hgt = p["x_min"], p["x_max"], p["y_half"], p["floor_depth"], p["height"]
    z_floor = -fd
    split = z_floor + 1.3
    rng = np.random.default_rng(5)

    def box(name, c, half, material):
        size = " ".join(f"{h:.4f}" for h in half)
        at = " ".join(f"{v:.4f}" for v in c)
        d.raw(f'<geom name="{name}" type="box" size="{size}" pos="{at}" material="{material}" {pm.VISUAL}/>')

    walls = wall_slabs(RoomSpec(x0, x1, yh, hgt))
    for name, ((wx, wy), (hx, hy)) in walls.items():
        box(f"wall_{name}_lo", (wx, wy, (z_floor + split) / 2), (hx, hy, (split - z_floor) / 2), "wall_lo")
        top = z_floor + hgt
        box(f"wall_{name}_hi", (wx, wy, (split + top) / 2), (hx, hy, (top - split) / 2), "wall_hi")
        # hazard-yellow kick strip along the foot of every wall
        box(
            f"kick_{name}",
            (wx, wy, z_floor + 0.05),
            (hx - 0.001 if hx > hy else hx + 0.004, hy - 0.001 if hy > hx else hy + 0.004, 0.05),
            "hazard",
        )

    kraft = KRAFT_TILE
    goods: dict[tuple, tuple[str, ...]] = {}  # size -> mesh keys

    d.mesh("dispatch", props.stock_card(0.125))

    def carton(name: str, size, centre_floor, yaw: float) -> None:
        if size not in goods:
            body, tape = props.closed_carton(size, kraft)
            k = len(goods)
            goods[size] = (d.mesh(f"goods_{k}", body), d.mesh(f"goods_{k}_tape", tape))
        at = (centre_floor[0], centre_floor[1], centre_floor[2] + size[2] / 2)
        d.geom(f"{name}-box", goods[size][0], "carton", at, yaw)
        d.geom(f"{name}-tape", goods[size][1], "tape", at, yaw)

        # Dispatch label on the aisle face. Keep the paper clear of the sealing tape.
        side = 1 if name.startswith("f1") else -1
        centre = np.array(at) + pm.rot_z(yaw) @ (0, side * (size[1] / 2 + 0.0003), 0.1 * size[2])
        d.geom(f"{name}-label", "dispatch", "stock", centre, yaw + math.pi / 2)

    def basket(name: str, size, centre_floor, yaw: float) -> None:
        if size not in goods:
            goods[size] = (d.mesh(f"goods_{len(goods)}", props.tote(size, 0.005)),)
        d.geom(f"{name}-bin", goods[size][0], "basket", centre_floor, yaw)

    racking: dict[tuple, str] = {}  # shape -> mesh key

    def rack_mesh(kind: str, *dims: float) -> str:
        key = (kind, *dims)
        if key not in racking:
            solid = pm.Solid()
            if kind == "post":  # on a base plate with two anchor bolts
                (h,) = dims
                plate = 0.006
                solid.add(pm.rounded_box((POST, POST, h - plate), 0.006), (0, 0, (h + plate) / 2))
                solid.add(pm.rounded_box((0.11, 0.09, plate), 0.002, 1), (0, 0, plate / 2))
                for s_ in (-1, 1):
                    solid.add(pm.cylinder(0.007, 0.006, 6, 0.001), (s_ * 0.042, 0, plate + 0.003))
            elif kind == "beam":  # between two posts, a connector plate at each end
                (length,) = dims
                solid.add(pm.rounded_box((length, BEAM[0], BEAM[1]), 0.005))
                for s_ in (-1, 1):
                    solid.add(pm.rounded_box((0.004, POST, 0.16), 0.0015, 1), (s_ * (length / 2 - 0.002), 0, 0))
            else:  # deck
                length, depth = dims
                solid.add(pm.rounded_box((length, depth, DECK_T), 0.003), uv=pm.tile_uv(STEEL_TILE))
            racking[key] = d.mesh(f"rack_{kind}_{len(racking)}", solid)
        return racking[key]

    def rack(tag, origin, along, length, depth, levels, h, sgn):
        """Steel racking along ``along`` ('x' or 'y') starting at ``origin`` (x, y of the wall-side corner);
        ``sgn`` is the side of the wall the rack stands on (it grows ``sgn * depth`` away from it)."""
        ox, oy = origin
        n_bays = max(1, round(length / 0.9))
        bay = length / n_bays
        yaw = 0.0 if along == "x" else math.pi / 2
        clear = bay - POST  # between two posts

        def pos(a, dd, z):  # a along the rack, dd out from the wall (towards the room)
            return (ox + a, oy + sgn * dd, z) if along == "x" else (ox + sgn * dd, oy + a, z)

        rows = (POST / 2, depth - POST / 2)
        for i in range(n_bays + 1):
            for j, dd in enumerate(rows):
                d.geom(f"{tag}-post{i}{j}", rack_mesh("post", h), "post", pos(i * bay, dd, z_floor), yaw)
        for lv in range(levels):
            z = z_floor + 0.25 + lv * (h - 0.3) / levels  # middle of this level's beams
            top = z + BEAM[1] / 2 + DECK_T  # where the goods stand
            for b in range(n_bays):
                mid = (b + 0.5) * bay
                for j, dd in enumerate(rows):
                    d.geom(f"{tag}-beam{lv}{b}{j}", rack_mesh("beam", clear), "beam", pos(mid, dd, z), yaw)
                d.geom(
                    f"{tag}-deck{lv}{b}",
                    rack_mesh("deck", clear - 0.004, depth - 0.010),
                    "deck",
                    pos(mid, depth / 2, top - DECK_T / 2),
                    yaw,
                )
                # goods on the deck, from a short list of sizes, 50 mm clear of the posts and of each other
                a, k = b * bay + POST / 2 + 0.05, 0
                while True:
                    kind = rng.random()
                    sizes = CARTONS if kind > 0.35 else BASKETS
                    size = sizes[int(rng.integers(len(sizes)))]
                    gap = float(rng.uniform(0.05, 0.09))
                    off = float(rng.uniform(-1.0, 1.0)) * min(0.03, (depth - 2 * POST - size[1]) / 2)
                    if a + size[0] > (b + 1) * bay - POST / 2 - 0.05:
                        break
                    at = pos(a + size[0] / 2, depth / 2 + off, top + 0.0005)
                    (carton if kind > 0.35 else basket)(f"{tag}g{lv}{b}{k}", size, at, yaw)
                    a += size[0] + gap
                    k += 1

    # racking along the front (x = x_max), left (y = +y_half) and back (x = x_min) walls
    rack("f1", (x1 - 0.04, -1.5), "y", 1.9, 0.55, 4, 2.2, -1)
    rack("l1", (0.3, yh - 0.04), "x", 1.8, 0.55, 4, 2.2, -1)
    rack("b1", (x0 + 0.04, 0.2), "y", 1.9, 0.5, 4, 2.2, 1)
    # a pallet with a layer of cartons near the front wall
    px, py = x1 - 0.7, 1.55
    d.part("pallet-wood", pallet((px, py, z_floor)), "wood")
    for ix in (0, 1):
        for iy in (0, 1):
            at = (px - 0.22 + 0.44 * ix, py - 0.22 + 0.44 * iy, z_floor + PALLET_H + 0.0005)
            carton(f"pcarton{ix}{iy}", (0.40, 0.40, 0.20), at, 0.0)


def hall_mjcf(
    asset_dir: Path,
    x_min: float,
    x_max: float,
    y_half: float,
    floor_depth: float,
    height: float,
    name: str = "packing_hall",
    design: str = DESIGN,
) -> Path:
    if design != DESIGN:
        raise ValueError(f"unknown hall design {design!r}")
    asset_dir.mkdir(parents=True, exist_ok=True)
    surfaces.save_map(asset_dir / "tex_wall_lo.png", _panel_lower(81))
    surfaces.save_map(asset_dir / "tex_stock.png", props.stock_label())
    surfaces.save_map(asset_dir / "tex_wall_hi.png", _panel_upper(82))
    surfaces.save_map(asset_dir / "tex_carton.png", paint.kraft(83, 256, 24))
    surfaces.save_map(asset_dir / "tex_board.png", surfaces.brushed(84, 256, (0.52, 0.52, 0.50), 0.05, 0.25))
    surfaces.save_map(asset_dir / "tex_wood.png", surfaces.brushed(85, 256, (0.66, 0.54, 0.38), 0.10, 0.20))
    p = hall_parameters(x_min, x_max, y_half, floor_depth, height)
    d = pm.Drawn(asset_dir)
    _hall(d, p)
    newline = "\n"
    xml = f"""<mujoco model="{name}">
  <compiler texturedir="." meshdir="."/>
  <asset>
    <texture name="t_stock" type="2d" file="tex_stock.png"/>
    <material name="stock" texture="t_stock" specular="0.1" shininess="0.2"/>
    <texture name="t_lo" type="2d" file="tex_wall_lo.png"/>
    <texture name="t_hi" type="2d" file="tex_wall_hi.png"/>
    <texture name="t_carton" type="2d" file="tex_carton.png"/>
    <texture name="t_board" type="2d" file="tex_board.png"/>
    <texture name="t_wood" type="2d" file="tex_wood.png"/>
    <material name="wall_lo" texture="t_lo" texrepeat="1 1" texuniform="true" specular="0.1" shininess="0.2"/>
    <material name="wall_hi" texture="t_hi" texrepeat="1 1" texuniform="true" specular="0.05" shininess="0.1"/>
    <material name="carton" texture="t_carton" specular="0.05" shininess="0.1"/>
    <material name="deck" texture="t_board" specular="0.3" shininess="0.3"/>
    <material name="wood" texture="t_wood" specular="0.05" shininess="0.1"/>
    <material name="tape" rgba="0.60 0.43 0.22 1" specular="0.45" shininess="0.5"/>
    <material name="post" rgba="0.10 0.28 0.62 1" specular="0.4" shininess="0.4"/>
    <material name="beam" rgba="0.86 0.42 0.08 1" specular="0.4" shininess="0.4"/>
    <material name="basket" rgba="0.12 0.36 0.78 1" specular="0.35" shininess="0.4"/>
    <material name="hazard" rgba="0.92 0.74 0.10 1"/>
{newline.join("    " + a for a in d.assets)}
  </asset>
  <worldbody>
    <body name="hall">
{newline.join("      " + g for g in d.geoms)}
    </body>
  </worldbody>
</mujoco>
"""
    path = asset_dir / f"{name}.xml"
    path.write_text(xml)
    return path


def build_hall_asset(parameters: dict, directory: Path) -> None:
    hall_mjcf(directory, **parameters).rename(directory / "model.xml")


def hall_asset(*, model_dir: str = "fixtures/packing_hall/v0", **overrides: float) -> Path:
    parameters = hall_parameters(**overrides)
    return resolve_model(model_dir, parameters, lambda d: build_hall_asset(parameters, d))
