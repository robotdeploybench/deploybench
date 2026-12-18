"""The one room every task stands in: four walls on the same footprint, closed corners, no roof (visual only).

World frame (+x towards the work area, z up). Every task uses ``STANDARD_ROOM``. Tasks vary in floor and wall finishes
(textures) and the props along the walls, never the size.

Corners: the two end walls (``front`` at x_max, ``back`` at x_min) span the whole outer width in y; the two side walls
(``left`` at +y, ``right`` at -y) span only the gap between the end walls' inner faces. The slabs touch but never
overlap, so no wall pokes through another and no coplanar faces fight at a corner.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoomSpec:
    x_min: float = -2.4  # inner face of the wall behind the robot (m)
    x_max: float = 3.0  # inner face of the front wall
    y_half: float = 3.0  # inner faces of the side walls are at +-y_half
    height: float = 3.2  # wall height above the floor
    thickness: float = 0.08


STANDARD_ROOM = RoomSpec()


def wall_slabs(room: RoomSpec = STANDARD_ROOM) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """``{name: ((centre x, centre y), (half x, half y))}`` of the four wall slabs, corners closed."""
    t = room.thickness
    cx = (room.x_min + room.x_max) / 2
    return {
        "front": ((room.x_max + t / 2, 0.0), (t / 2, room.y_half + t)),
        "back": ((room.x_min - t / 2, 0.0), (t / 2, room.y_half + t)),
        "left": ((cx, room.y_half + t / 2), ((room.x_max - room.x_min) / 2, t / 2)),
        "right": ((cx, -room.y_half - t / 2), ((room.x_max - room.x_min) / 2, t / 2)),
    }
