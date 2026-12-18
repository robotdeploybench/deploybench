"""Configuration of the artichoke-loading task (simulator-free).

The defaults are the values in the evidence card (``params.py``); ``params.check()`` verifies
that the two agree. Machine geometry lives in ``assets.fixtures.artichoke_peeler.model.PeelerGeom``;
layout defaults come from the versioned JSON scene blueprint.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from deploybench.assets.fixtures.artichoke_peeler.model import PeelerGeom
from deploybench.assets.scenes.artichoke_loading.blueprint import LAYOUT
from deploybench.tasks.common.protocol import MEAN_BOOTSTRAP, standard_protocol

PLANT_INDEX_PERIOD_S = 1.10  # time per hole measured on the plant video (n = 8, SD 0.05 s)
# The three plate speeds of the evaluation protocol, as time per hole (s). Fixed as shares of the plant speed
# (D-040), not tuned to any controller: L1 = 25 %, L2 = 50 % (official and default), L3 = 75 %.
PACE_LEVELS = {"L1": 4.40, "L2": 2.20, "L3": 1.47}
OFFICIAL_LEVEL = "L2"
# The second setup (D-041): the chute keeps this many heads in the housing, for a long session at the same speeds
SUSTAINED_PILE = 10
SUSTAINED_SESSION_S = 600.0
SIM_DT = 0.005  # physics step (s); control runs at 20 Hz. At 10 ms the pads sank 17-27 mm into the heads


@dataclass
class MachineConfig:
    """Process parameters of the peeler (geometry lives in PeelerGeom)."""

    plate_motion: str = "continuous"  # maintainer choice; "indexed" retains the video-derived dwell law
    index_period_s: float = PACE_LEVELS[OFFICIAL_LEVEL]  # time per hole (one level of PACE_LEVELS)
    index_move_s: float = 0.45  # measured plate motion per index (0.40-0.48 s); dwell = 0.65 s
    start_delay_s: float | None = None  # optional first judging deadline (does not delay continuous rotation)
    discharge_steps: int = 8  # hole content is processed/removed this many steps after loading
    tray_rpm: float = 1.0  # only for geom.tray_mode == "continuous"

    def __post_init__(self) -> None:
        if self.plate_motion not in {"continuous", "indexed"}:
            raise ValueError("plate_motion must be 'continuous' or 'indexed'")
        if self.index_period_s <= 0:
            raise ValueError("index_period_s must be positive")
        if self.plate_motion == "indexed" and not 0 < self.index_move_s <= self.index_period_s:
            raise ValueError("require 0 < index_move_s <= index_period_s")

    @property
    def rate_per_min(self) -> float:
        return 60.0 / self.index_period_s

    @property
    def t0(self) -> float:
        """First judgement: half a pitch in continuous mode, first motion in indexed mode."""
        if self.start_delay_s is not None:
            return self.start_delay_s
        return self.index_period_s / 2 if self.plate_motion == "continuous" else self.index_period_s - self.index_move_s

    def index_count_at(self, t: float) -> int:
        """Number of loading deadlines reached at or before sim time t."""
        return 0 if t < self.t0 else int(math.floor((t - self.t0) / self.index_period_s)) + 1


@dataclass
class ArtichokeConfig:
    n_pool: int = 80
    # A closed batch (D-039): ``pile_init`` heads at reset and, with ``pile_target`` 0, no chute supply. A positive
    # target makes the chute keep the heap at least that large.
    pile_target: int = 0
    pile_init: int = 10
    # where the heap is spawned: within this half angle of the loading front (180 = all round the tray, which does not
    # turn, so heads at the back never reach the window) and no closer to the tray centre than ``pile_r_min``
    pile_sector_deg: float = 55.0
    pile_r_min: float = 0.13
    # Within arm's reach at the start: every settled head centre at least this far (machine-local x') from the tray
    # centre towards the front (0.13 = world x <= 0.72 m). Heads that end up deeper, or off the tray, are dropped
    # again before t = 0, up to ``pile_redrops`` rounds. None turns the check off.
    pile_min_front_x: float | None = 0.13
    pile_redrops: int = 20
    settle_steps: int = 300  # minimum settle during reset (1.5 s at SIM_DT, before t = 0)
    # After those steps (a floor, not an addition) the reset keeps stepping (still before t = 0) until every body of the heap is quiet, so that
    # the session starts from a heap at rest and not one still rolling (RTB-2.5.1). Sleep tolerance is raised for this
    # phase only, so bodies that only creep or jitter fall asleep; it is restored before the session starts.
    settle_quiet_speed: float = 1e-3  # m/s and rad/s: largest body speed that counts as quiet (a sleeping body is 0)
    settle_max_steps: int = 1200  # cap on the whole settle (settle_steps included), defined at SIM_DT: 6 s
    settle_check_steps: int = 20  # steps between quiet checks, defined at SIM_DT: 0.1 s
    settle_sleep_tolerance: float = 0.05  # m/s, sleep tolerance during the quiet phase (scene default 5 mm/s)
    d_mean: float = 0.068  # head caliber distribution (truncated normal), m
    d_sd: float = 0.008
    d_min: float = 0.055
    d_max: float = 0.090
    h_ratio: tuple[float, float] = (1.00, 1.15)  # head height / diameter
    stem_len: tuple[float, float] = (0.015, 0.040)
    stem_ratio: tuple[float, float] = (0.20, 0.28)  # stem diameter / head diameter
    mass_ref_g: float = 115.0  # at d_ref (Alcachofa de Tudela PGI: 60-70 mm, 110-120 g)
    d_ref: float = 0.065
    friction: float = 0.8
    supply_rate_per_s: float = 2.0  # chute delivery rate while the pile is below target
    # machine-local x' of the chute drop: within the arms' reach (the housing inlet itself, 0.08, is too deep)
    supply_x: float | None = 0.19
    loose_recycle_s: float = 3.0
    drop_recycle_s: float = 1.0
    require_upright: bool = False
    upright_tol_deg: float = 30.0
    # Release gate (RTB-2.8.26): a head seated in the judged hole counts only if no robot body touched it during the
    # last ``release_untouched_s`` before the deadline, otherwise the hole is ``missed`` and its event carries
    # ``"held": n``. None or 0 disables the gate (the earlier judge, which paid for a head held over the hole).
    release_untouched_s: float | None = 0.25
    shape_seed: int = 11

    def __post_init__(self) -> None:
        if self.release_untouched_s is not None and self.release_untouched_s < 0:
            raise ValueError("release_untouched_s must be None, 0 (off) or positive")


@dataclass
class LayoutConfig:
    """The generic robot station: a work table where the operator stands; robots mount on it per card."""

    station_x_local: float = LAYOUT["station_x_local"]  # station origin in machine-local x' (from the plate axis)
    station_y_local: float = LAYOUT["station_y_local"]
    table_h: float = LAYOUT["table_h"]  # top surface above the floor, flush with the machine deck
    table_w: float = LAYOUT["table_w"]  # along the machine front (machine-local y')
    table_d: float = LAYOUT["table_d"]  # towards the machine (machine-local x')
    table_t: float = LAYOUT["table_t"]  # top thickness
    table_front: float = LAYOUT["table_front"]  # station origin to the machine-side edge of the top


@dataclass
class ArtichokeTaskConfig:
    geom: PeelerGeom = field(default_factory=PeelerGeom)
    machine: MachineConfig = field(default_factory=MachineConfig)
    artichoke: ArtichokeConfig = field(default_factory=ArtichokeConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)

    seat_radius_m: float | None = None

    def to_dict(self) -> dict:
        values = asdict(self)
        if self.seat_radius_m is None:
            del values["seat_radius_m"]  # Preserve native v0 and earlier recordings.
        return values

    @property
    def floor_z(self) -> float:
        """World z of the floor: the world origin is the station, on the table top."""
        return -self.layout.table_h

    @property
    def station_gap(self) -> float:
        """Distance from the cabinet front to the machine-side edge of the station table (m)."""
        return self.layout.station_x_local - self.layout.table_front - self.geom.cab_front


def cycloid(u: float) -> tuple[float, float]:
    """Cycloidal index law (position fraction, velocity fraction per unit u) for u in [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u - math.sin(2 * math.pi * u) / (2 * math.pi), 1.0 - math.cos(2 * math.pi * u)


# Frozen evaluation protocol
PROTOCOL = standard_protocol(
    "ArtichokeLoading-v0",
    session_s=120.0,  # simulated machine time per session (~55 holes at 2.20 s for a batch of 10, retries included)
    aggregation={
        "batch_yield": "pooled batch heads, Wilson 95 % interval",
        "fill_rate": "pooled holes, Wilson 95 % interval",
        "loads_per_min": MEAN_BOOTSTRAP,
    },
)

# Every level is run with the same seeds, batch and session length and reported on its own (never pooled or averaged).
PROTOCOL["levels"] = {name: {"machine.index_period_s": period} for name, period in PACE_LEVELS.items()}
PROTOCOL["official_level"] = OFFICIAL_LEVEL

# Sustained setup (D-041): the same speeds with the chute resupplying, over a longer session
for _name, _period in PACE_LEVELS.items():
    PROTOCOL["levels"][f"{_name}-sustained"] = {
        "machine.index_period_s": _period,
        "artichoke.pile_target": SUSTAINED_PILE,
    }
PROTOCOL["level_session_s"] = {f"{name}-sustained": SUSTAINED_SESSION_S for name in PACE_LEVELS}

# Development revision. Earlier evidence belongs to the archived, pre-release definition.
PROTOCOL["process_revision"] = "head-centred-hull-spawn-single-credit-1"
