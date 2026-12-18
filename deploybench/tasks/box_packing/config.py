"""Configuration of the box-packing task (simulator-free).

The defaults are the values in the evidence card (``params.py``); ``params.check()`` verifies
that the two agree. Layout defaults come from the versioned JSON scene blueprint.

Frame: the world origin is the robot station (on its top surface), ``+x`` towards the bench,
``+y`` to the robot's left, ``+z`` up; the floor is at ``-table_h``; the bench top is flush with
the station top (z = 0).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from deploybench.assets.scenes.box_packing.blueprint import LAYOUT
from deploybench.tasks.common.protocol import MEAN_BOOTSTRAP, standard_protocol

# physics step (s); control runs at 20 Hz. At 0.01 s the contact time constant cannot go below 2 dt = 20 ms, and
# a held box rang up to 4 mm into the pads; with 0.005 s the grip stays within about 1 mm (measured, expert docs)
SIM_DT = 0.005


@dataclass
class BoxConfig:
    """The retail product box (a flat printed sleeve on a green tray): size, mass, friction, pool."""

    width: float = 0.045  # m, across (local x)
    length: float = 0.185  # m, along (local y)
    thickness: float = 0.028  # m (local z)
    mass_kg: float = 0.100
    friction: float = 0.5
    n_pool: int = 50  # free bodies in the scene: the 48 of the batch plus 2 spare


@dataclass
class CartonConfig:
    """The open corrugated shipping carton (inner size) and when it counts as full."""

    inner_x: float = 0.44  # m, along the boxes' length: two boxes end to end plus 70 mm of slack
    inner_y: float = 0.41  # m, across the boxes' width: 6 boxes at 60 mm pitch plus 32.5 mm to each wall
    cols: int = 6  # boxes side by side across the width (each arm fills half of them)
    pitch: float = 0.060  # m between box centres in the carton: 15 mm gaps for the fingers
    wall_h: float = 0.12  # m, wall height above the inner floor
    wall_t: float = 0.004
    floor_t: float = 0.004
    flap_m: float = 0.135  # visual flap length
    layers: int = 4  # to just under the rim
    capacity: int = 48  # valid boxes that fill it: 4 layers x 6 across x 2 end to end
    finish_s: float = 2.0  # the episode ends this long after the carton is full (the arms clear it)


@dataclass
class SupplyConfig:
    """The two product supplies (one in reach of each arm): a block of boxes laid flat on the bench.

    Boxes lie with their length along x (away from the operator, as in the footage), side by side along y.
    """

    cols: int = 4  # boxes side by side along y
    layers: int = 6
    pitch: float = 0.070  # m between box centres across the width: a 25 mm gap for the fingers (assumption)
    jitter_xy: float = 0.003  # m, uniform scatter of each box in the initial and restocked block
    jitter_yaw_deg: float = 2.0
    restock_s: float = 4.0  # boxes a human removed come back to their emptied supply after this long
    clearance_m: float = 0.20  # no restock while a box is within this half extent (x and y) of the supply centre


def supply_pitch(s: SupplyConfig) -> float:
    """Pitch of the supply blocks: ``pitch`` unless a custom supply config widens it."""
    return getattr(s, "supply_pitch", s.pitch)


@dataclass
class JudgeConfig:
    """What counts as a packed box and how assists are charged."""

    flat_tol_deg: float = 12.0  # tilt of the box's thin axis from vertical
    yaw_tol_deg: float = 12.0  # angle of the long axis from the carton's long axis (x), about vertical
    rest_mm: float = 0.5  # displacement between two 50 ms checks below which a box is at rest
    pack_hold_s: float = 0.5  # a valid box at rest this long is packed
    rework_s: float = 4.0  # a box at rest in the carton but not valid this long is taken out by a human
    loose_recycle_s: float = 3.0  # a box resting on the bench or station outside supply and carton this long
    drop_recycle_s: float = 1.0  # a box on the floor this long
    settle_steps: int = 240  # physics steps to settle the initial blocks during reset (before t = 0): 1.2 s


@dataclass
class LayoutConfig:
    """Station table (robots mount on it), bench and where the carton and the supplies stand."""

    table_h: float = LAYOUT["table_h"]  # station top above the floor
    table_w: float = LAYOUT["table_w"]
    table_d: float = LAYOUT["table_d"]
    table_t: float = LAYOUT["table_t"]
    table_front: float = LAYOUT["table_front"]
    bench_front: float = LAYOUT["bench_front"]  # station origin to the near edge of the bench top
    bench_depth: float = LAYOUT["bench_depth"]
    bench_width: float = LAYOUT["bench_width"]
    bench_t: float = LAYOUT["bench_t"]
    carton_x: float = LAYOUT["carton_x"]  # centre of the carton's footprint
    carton_y: float = LAYOUT["carton_y"]
    supply_y: float = LAYOUT["supply_y"]  # supplies centred at +-supply_y (left arm +, right arm -)


@dataclass
class BoxPackingTaskConfig:
    box: BoxConfig = field(default_factory=BoxConfig)
    carton: CartonConfig = field(default_factory=CartonConfig)
    supply: SupplyConfig = field(default_factory=SupplyConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)

    order_mode: bool = False

    def to_dict(self) -> dict:
        values = asdict(self)
        # Keep native v0 manifests and fingerprints stable. The opt-in rule is replayable.
        if not self.order_mode:
            del values["order_mode"]
        return values

    @property
    def floor_z(self) -> float:
        """World z of the floor: the world origin is the station, on the table top."""
        return -self.layout.table_h

    @property
    def inner_floor_z(self) -> float:
        """World z of the carton's inner floor (the bench top is z = 0)."""
        return self.carton.floor_t

    @property
    def box_half(self) -> tuple[float, float, float]:
        b = self.box
        return b.width / 2, b.length / 2, b.thickness / 2

    @property
    def supply_per_side(self) -> int:
        return self.supply.cols * self.supply.layers

    def bench_zones(self) -> dict:
        """Footprints the bench painter marks (station frame): carton ``[cx, cy, dx, dy]``, supply ``[cx, |cy|, dx, dy]``."""
        lay, c, s, b = self.layout, self.carton, self.supply, self.box
        return {
            "carton": [lay.carton_x, lay.carton_y, c.inner_x + 2 * c.wall_t, c.inner_y + 2 * c.wall_t],
            "supply": [lay.carton_x, lay.supply_y, b.length, (s.cols - 1) * supply_pitch(s) + b.width],
        }

    def supply_slot(self, side: int, col: int, layer: int) -> tuple[float, float, float]:
        """World centre of a supply slot. ``side`` 0 = left (+y), 1 = right (-y); col 0 is nearest the carton."""
        lay, s = self.layout, self.supply
        sign = 1.0 if side == 0 else -1.0
        x = lay.carton_x
        y = lay.carton_y + sign * (lay.supply_y + (col - (s.cols - 1) / 2) * supply_pitch(s))
        z = self.box.thickness * (layer + 0.5)
        return x, y, z

    def carton_slot(self, side: int, k: int, layer: int) -> tuple[float, float, float]:
        """World centre of the arm's ``k``-th carton slot of a layer (k = 0..cols-1): the packing pattern.

        The carton holds ``cols`` (6) boxes across (y) and 2 end to end (x). Each arm owns its half of the width (left
        arm +y). Its order is: the columns of a first row from the outer one inwards, then the same of the other row.
        The left arm starts with the far row, the right arm with the near row, so the arms work in different rows.
        """
        lay, c = self.layout, self.carton
        half = c.cols // 2
        pad = 0.020  # m between a box end and the carton wall
        x_off = c.inner_x / 2 - self.box.length / 2 - pad
        far = (k // half == 0) == (side == 0)
        x = lay.carton_x + (x_off if far else -x_off)
        y = lay.carton_y + (1.0 if side == 0 else -1.0) * (c.cols / 2 - 0.5 - (k % half)) * c.pitch
        z = c.floor_t + self.box.thickness * (layer + 0.5)
        return x, y, z


def quat_yaw(yaw: float) -> tuple[float, float, float, float]:
    """wxyz of a rotation about +z."""
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


# Frozen evaluation protocol
PROTOCOL = standard_protocol(
    "BoxPacking-v0",
    session_s=600.0,  # simulated time per session (10 min)
    aggregation={
        "boxes_per_min": MEAN_BOOTSTRAP,
        "packing_yield": "pooled packed boxes over packed plus reworked, Wilson 95 % interval",
    },
)

PROTOCOL["validation_revision"] = "released-carton-retention-v2"
