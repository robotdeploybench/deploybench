"""Configuration of the camshaft-tending task (simulator-free).

The defaults are the values in the evidence card (``params.py``); ``params.check()`` verifies
that the two agree. Fixture geometry lives in ``assets.fixtures.camshaft_conveyor.model.ConveyorGeom``
and ``assets.fixtures.camshaft_rack.model.RackGeom``; layout defaults come from the versioned JSON
scene blueprint.

The direction of the work (read from the source clip): camshafts are taken out of two racks, where
they stand on end, and laid across the pockets of a moving slat conveyor. The racks are the supply;
the conveyor sets the pace and never waits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from deploybench.assets.fixtures.camshaft_conveyor.model import ConveyorGeom
from deploybench.assets.fixtures.camshaft_rack.model import RackGeom
from deploybench.assets.scenes.camshaft_tending.blueprint import LAYOUT
from deploybench.tasks.common.protocol import MEAN_BOOTSTRAP, standard_protocol

SIM_DT = 0.005  # physics step (s); control runs at 20 Hz. A firm, hard-pad grasp of a 1.1 kg shaft needs 5 ms (at 10 ms it rattles)

# The three line paces of the evaluation protocol (period_s: time per pocket). L2 is the official one and the default.
PACE_LEVELS = {"L1": 10.0, "L2": 8.0, "L3": 6.0}
OFFICIAL_LEVEL = "L2"
# Line time (s) before which judged pockets are not scored: they cross the judging line before any controller can
# have laid a first part (at every level)
WARMUP_S = 21.5


@dataclass
class LineConfig:
    """The conveyor and its pace (geometry lives in ConveyorGeom)."""

    period_s: float = PACE_LEVELS[OFFICIAL_LEVEL]  # time per slat pitch: one pocket passes the judging line this often
    judge_x: float = 0.44  # conveyor-frame x' (m) of the judging line, just past the arms' reach
    loose_recycle_s: float = 3.0  # a part resting outside slat, rack socket and gripper this long is cleared (spilled)
    drop_recycle_s: float = 1.0  # a part on the floor this long is cleared (dropped)
    settle_steps: int = 300  # physics steps to let the rack stock settle during reset (before t = 0)

    def __post_init__(self) -> None:
        if self.period_s <= 0:
            raise ValueError("period_s must be positive")


@dataclass
class PartConfig:
    n_pool: int = 30
    n_types: int = 4  # part numbers: parts of one type are identical (shape, mass), so they share their model files
    tail_neg: tuple[float, float] = (0.035, 0.055)  # end stub beyond the last journal, -x side (m)
    tail_pos: tuple[float, float] = (0.045, 0.075)  # +x side, carries the collar (m)
    journal_r: tuple[float, float] = (0.0140, 0.0150)  # m
    mass_ref_g: float = 1100.0  # at l_ref
    l_ref: float = 0.45
    friction: float = 0.5
    shape_seed: int = 21


@dataclass
class SeatConfig:
    """When a camshaft on a slat counts as seated in its pocket (judged at the judging line)."""

    tol_line: float = 0.015  # m: part centre to the slat centre, along the line
    tol_axis: float = 0.030  # m: part centre to the slat centre, along the part axis (across the line)
    tol_z: float = 0.006  # m: axis height from its seated value
    tol_deg: float = 8.0  # part axis to the pocket axis (across the line)
    collar_to_robot: bool = True  # the collar end must point towards the robot side of the line (as in the clip)


@dataclass
class SupplyConfig:
    """The racks as supply: a finite stock standing in sockets, refilled off-scene when low."""

    refill_below: int = 2  # a rack holding fewer standing parts than this is low ...
    restock_s: float = 15.0  # ... and its empty sockets are refilled this long after it went low ...
    clearance_m: float = 0.15  # ... once no robot body is within this distance of the rack's footprint
    stand_tol: float = 0.025  # m: a part stands in its socket while its lower end is this close to the socket
    stand_tol_deg: float = 6.0  # ... and its axis this close to the socket's lean
    # per rack (far side, station side): parts stand collar up. The far arm faces the station arm, so a part it
    # takes collar up ends with the collar on the same side of the line as the station arm's
    collar_up: tuple[bool, bool] = (True, False)


@dataclass
class LayoutConfig:
    """The generic robot station and where the conveyor and racks stand relative to it."""

    table_h: float = LAYOUT["table_h"]  # top surface above the floor
    table_w: float = LAYOUT["table_w"]
    table_d: float = LAYOUT["table_d"]
    table_t: float = LAYOUT["table_t"]
    table_front: float = LAYOUT["table_front"]  # station origin to the conveyor-side edge of the top
    conveyor_x: float = LAYOUT["conveyor_x"]  # world x of the pocket centres (the conveyor frame origin)
    conveyor_y: float = LAYOUT["conveyor_y"]  # world y of the downstream end of the chain
    conveyor_yaw_deg: float = LAYOUT["conveyor_yaw_deg"]  # -90: x' (upstream) is world -y, the line runs towards +y
    rack_x: float = LAYOUT["rack_x"]  # world x of the station-side rack centre (the other mirrors it across the line)
    rack_y: float = LAYOUT["rack_y"]  # both racks are centred at y = -rack_y (the upstream end)
    rack_yaw_deg: float = LAYOUT["rack_yaw_deg"]  # both racks are turned by this plus half a turn about z


@dataclass
class CamshaftTaskConfig:
    conveyor: ConveyorGeom = field(default_factory=ConveyorGeom)
    rack: RackGeom = field(default_factory=RackGeom)
    line: LineConfig = field(default_factory=LineConfig)
    part: PartConfig = field(default_factory=PartConfig)
    seat: SeatConfig = field(default_factory=SeatConfig)
    supply: SupplyConfig = field(default_factory=SupplyConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)

    require_end_journals: bool = False

    def to_dict(self) -> dict:
        values = asdict(self)
        # Keep native v0 manifests and fingerprints stable. The opt-in rule is replayable.
        if not self.require_end_journals:
            del values["require_end_journals"]
        return values

    @property
    def floor_z(self) -> float:
        """World z of the floor: the world origin is the station, on the table top."""
        return -self.layout.table_h

    @property
    def speed(self) -> float:
        """Chain speed (m/s)."""
        return self.conveyor.pitch / self.line.period_s

    @property
    def rate_per_min(self) -> float:
        return 60.0 / self.line.period_s

    @property
    def judge_q(self) -> float:
        """Slide position (distance travelled from the upstream end) at which a slat crosses the judging line."""
        c = self.conveyor
        return c.loop - c.pitch / 2 - self.line.judge_x


# Frozen evaluation protocol
PROTOCOL = standard_protocol(
    "CamshaftTending-v0",
    session_s=600.0,  # simulated line time per session (10 min; 60, 75 or 100 slats)
    aggregation={
        "fill_rate": "pooled slats, Wilson 95 % interval",
        "loaded_per_min": MEAN_BOOTSTRAP,
    },
)

# Every level is run with the same seeds and session length and reported on its own (never pooled or averaged).
PROTOCOL["levels"] = {name: {"line.period_s": period} for name, period in PACE_LEVELS.items()}
PROTOCOL["official_level"] = OFFICIAL_LEVEL
PROTOCOL["warmup_s"] = WARMUP_S

# Development revision. Earlier evidence belongs to the archived, pre-release definition.
PROTOCOL["process_revision"] = "shaft-clear-spawn-contacts-supported-single-credit-2"
