"""Configuration of the screw-sorting task (simulator-free).

The defaults are the values in the evidence card (``params.py``); ``params.check()`` verifies that
the two agree. Fixture geometry lives in ``assets.fixtures``; layout defaults come from the
versioned JSON scene blueprint.

World frame (the robot station's top surface, as in ``assets.scenes.screw_sorting.blueprint``): +x away from
the robot towards the bench, +y to the operator's left, z up; the bench top is at z = 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from deploybench.assets.fixtures.carton.model import CartonGeom
from deploybench.assets.fixtures.sorting_bin.model import BinGeom
from deploybench.assets.fixtures.workbench.model import BenchGeom
from deploybench.assets.objects.screws.model import SCREW_TYPES, ScrewType
from deploybench.assets.scenes.screw_sorting.blueprint import LAYOUT
from deploybench.tasks.common.protocol import MEAN_BOOTSTRAP, standard_protocol

SIM_DT = 0.005  # physics step (s); control runs at 20 Hz. 4 mm parts need a finer step than the artichokes' 0.01 s


@dataclass(frozen=True)
class ScrewConfig:
    """The screws and the batch: all of it lies in the box at reset, the bin starts empty, nothing is refilled."""

    types: tuple[ScrewType, ...] = SCREW_TYPES
    per_type: int = 8  # free bodies per type in the pool (24 in all: the cap on simultaneous free bodies)
    batch_per_type: int = 5  # parts of each type to sort: the standard batch (2: debugging; 8: dense)
    spawn_gap: float = 0.008  # m: free space between two parts as they are put into the box
    friction: float = 0.7  # steel part on steel / plastic / cardboard / gripper pad (sliding)
    settle_s: float = 0.8  # initial parts settle in the box during reset (outside machine time)

    @property
    def n_pool(self) -> int:
        return self.per_type * len(self.types)

    @property
    def n_batch(self) -> int:
        return self.batch_per_type * len(self.types)


@dataclass(frozen=True)
class JudgeConfig:
    """When a part counts as sorted, and how what the operator would have to clear is cleared."""

    rest_s: float = 0.30  # a released part must lie still in a compartment this long
    rest_speed: float = 0.03  # m/s, between two checks
    loose_s: float = 1.5  # a part loose on the bench (outside box and bin) this long is an assist
    fall_z: float = -0.10  # a part below this height (fallen off the bench) is an assist at once


@dataclass(frozen=True)
class LayoutConfig:
    """Station table and the place of box and bin on the bench (world frame, metres)."""

    table_h: float = LAYOUT["table_h"]
    table_w: float = LAYOUT["table_w"]
    table_d: float = LAYOUT["table_d"]
    table_t: float = LAYOUT["table_t"]
    table_front: float = LAYOUT["table_front"]
    bench_front: float = LAYOUT["bench_front"]  # the bench's near edge (it abuts the station deck)
    box_x: float = LAYOUT["box_x"]  # centre of the box footprint
    box_y: float = LAYOUT["box_y"]
    bin_x: float = LAYOUT["bin_x"]  # centre of the bin footprint
    bin_y: float = LAYOUT["bin_y"]


@dataclass(frozen=True)
class ScrewSortingConfig:
    screws: ScrewConfig = field(default_factory=ScrewConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    bin: BinGeom = field(default_factory=BinGeom)
    box: CartonGeom = field(default_factory=CartonGeom)
    bench: BenchGeom = field(default_factory=BenchGeom)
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

    # ------------------------------------------------------------ derived geometry (world frame)

    @property
    def box_centre(self) -> tuple[float, float]:
        return (self.layout.box_x, self.layout.box_y)

    @property
    def bin_centre(self) -> tuple[float, float]:
        return (self.layout.bin_x, self.layout.bin_y)

    def compartment_of_kind(self, kind: int) -> int:
        """Index of the compartment (counted from -y) that holds fastener type ``kind``."""
        return self.bin.kinds.index(kind)

    def compartment_centre(self, kind: int) -> tuple[float, float]:
        """World (x, y) of the middle of the compartment of type ``kind``."""
        j = self.compartment_of_kind(kind)
        return (self.layout.bin_x, self.layout.bin_y + self.bin.compartment_y(j))


# Frozen evaluation protocol
PROTOCOL = standard_protocol(
    "ScrewSorting-v0",
    session_s=180.0,  # time limit of one batch of 15 (about 45 s at the human pace)
    aggregation={
        "placed_fraction": "correct parts / batch parts, pooled, Wilson 95 % interval (headline)",
        "success_rate": "sessions with the whole batch correct, Wilson 95 % interval",
        "completion_s": "median over completed sessions, with their number",
        "completion_with_latency_s": "median over completed sessions of completion_s plus controller compute time",
        "controller_latency_ms_mean": "mean over sessions of the compute time per control step",
        "accuracy": "pooled judged parts (correct / (correct + wrong)), Wilson 95 % interval",
        "sorted_per_min": MEAN_BOOTSTRAP,
    },
)

PROTOCOL["validation_revision"] = "released-compartment-retention-v2"
