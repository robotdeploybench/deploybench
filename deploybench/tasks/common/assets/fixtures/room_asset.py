"""Shared wall geometry, finishes and parameters for the standard room."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from deploybench.tasks.common.assets.fixtures import packing_paint as paint
from deploybench.tasks.common.assets.fixtures.room import STANDARD_ROOM, RoomSpec, wall_slabs

PX = 512
SPLIT = 1.1  # m above the floor: dado below, wall above


def room_parameters(palette: str, design: str, room: RoomSpec = STANDARD_ROOM) -> dict:
    return {**asdict(room), "palette": palette, "design": design}


def wall_tile(seed: int, base, seam: float, tile_rows: int, tile_cols: int) -> np.ndarray:
    """A 1 m wall tile: base colour, soft grime, and seams every ``1 / tile_cols`` m across, ``1 / tile_rows`` up."""
    rng = np.random.default_rng(seed)
    s = (PX, PX)
    img = np.ones((PX, PX, 3)) * base
    img *= (1 + 0.04 * paint.noise(rng, s, (4, 4)) + 0.02 * paint.noise(rng, s, (60, 60)))[..., None]
    rows = np.linspace(1, 0, PX)[:, None]
    img = paint.mix(
        img, tuple(0.55 * c for c in base), 0.25 * paint.smooth(0.6, 1.0, paint.noise(rng, s, (6, 6)) + 0.4 * rows)
    )
    for k in range(tile_cols):
        x = k * PX // tile_cols
        img[:, x : x + 2] *= seam
    for k in range(tile_rows):
        y = k * PX // tile_rows
        img[y : y + 2, :] *= seam
    return np.clip(img, 0, 1)


def room_xml(p: dict) -> str:
    """The four walls and their foot strips (the same boxes for every palette)."""
    room = RoomSpec(p["x_min"], p["x_max"], p["y_half"], p["height"], p["thickness"])
    geoms: list[str] = []

    def box(name, c, half, material):
        geoms.append(
            f'<geom name="{name}" type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
            f'pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" material="{material}" contype="0" conaffinity="0" density="0" group="1"/>'
        )

    top = room.height
    for name, ((wx, wy), (hx, hy)) in wall_slabs(room).items():
        box(f"wall_{name}_lo", (wx, wy, SPLIT / 2), (hx, hy, SPLIT / 2), "wall_lo")
        box(f"wall_{name}_hi", (wx, wy, (SPLIT + top) / 2), (hx, hy, (top - SPLIT) / 2), "wall_hi")
        thin_x = hx < hy
        box(
            f"kick_{name}",
            (wx, wy, 0.05),
            (hx + 0.004 if thin_x else hx - 0.001, hy - 0.001 if thin_x else hy + 0.004, 0.05),
            "hazard",
        )

    return "\n".join("      " + g for g in geoms)
