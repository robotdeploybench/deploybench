"""Configuration of BoxFolding-v0 (simulator-free).

The defaults are the values in the evidence card (``params.py``); ``params.check()`` verifies that the two agree.
Layout defaults come from the versioned JSON scene blueprint, the box's dimensions and material from the box
generator's own dataclass (:class:`deploybench.assets.objects.folding_box.model.FoldingBoxParams`, simulator-free).

Frame: the world origin is the centre of the bench top (z = 0), ``+x`` along the long side (the ALOHA arm bases face
each other along it, left arm at x = -0.469), ``+y`` across the bench (away from the front camera), ``+z`` up; the
floor is at ``-table_h``.

Operation: one flat die-cut blank lies on the bench; two arms fold it into an open box; a human then takes the box
away and puts the next flat blank down ``blank_gap_s`` later. A session is a continuous stretch of machine time.

Second setup (``jig.enabled``, protocol level ``jig``): the bench carries a folding jig and a feeder with a pile of
flat blanks. The robot takes the blank the feeder presents, lays it on the jig, pushes its floor down (the jig turns
the four walls up), pushes the inner leaves of the side walls over and takes the box out onto the bench. Results of
the two setups are never pooled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from deploybench.assets.objects.folding_box.model import FoldingBoxParams
from deploybench.assets.scenes.box_folding.blueprint import LAYOUT

SIM_DT = 0.005  # physics step (s); control runs at 20 Hz

BoxConfig = FoldingBoxParams  # the blank's dimensions, material and crease model are the generator's parameters


@dataclass
class BlankConfig:
    """How a new flat blank arrives and when a human steps in."""

    video_start: bool = (
        True  # pre-creased blank: back wall standing, front wall part way up (60-80 degrees), side walls flat
    )
    jitter_xy: float = 0.02  # m, uniform scatter of the floor centre around the blank spot
    jitter_yaw_deg: float = 10.0  # uniform scatter of the yaw (the box generator's default is 0.17 rad)
    gap_s: float = 8.0  # a new blank lies on the bench this long after the last one left it (operator turnover)
    timeout_s: float = 90.0  # a blank not folded within this long is taken away by the operator (assist)
    settle_steps: int = 100  # physics steps to settle the first blank during reset (before t = 0)


@dataclass
class JudgeConfig:
    """What counts as folded and how assists are charged."""

    target: str = "open"  # "open": walls up (what the video shows); "closed": walls up, lid horizontal, tuck in
    hold_s: float = 1.0  # the folded state must stand this long, flat on the bench and released by both grippers
    floor_tilt_deg: float = 20.0  # the floor's normal within this of vertical
    floor_z_tol: float = 0.01  # m, the floor lies within this of the bench top (not held up in the air)
    start_rad: float = 0.35  # a crease beyond this angle starts the fold (``fold_started``)
    down_rad: float = 1.05  # a wall that was up and falls below this angle is down again (``side_down``)
    touch_gap_s: float = 1.0  # a gripper contact more than this after the previous one is a new touch
    drop_recycle_s: float = 1.0  # a blank on the floor this long is dropped (assist)
    stray_half_x: float = 0.40  # m, the blank's centre further than this along x (or ...)
    stray_half_y: float = 0.34  # m, ... along y from the bench centre this long is strayed (assist)
    stray_s: float = 3.0
    remove_s: float = 2.0  # the folded box stays this long on the bench before the operator takes it


@dataclass
class JigConfig:
    """The tool-assisted setup: a folding jig and a blank feeder on the bench (``assets/fixtures/box_folding_jig/model``).

    The jig's opening follows the box's floor, its depth the wall height; the numbers here are the remaining choices.
    """

    enabled: bool = False  # False: the bare bench (the task's default setup)
    clearance: float = 0.003  # m, gap between the floor's edge and a roller, all round
    roller_r: float = 0.008  # m, roller radius
    side_drop: float = 0.012  # m, side rollers engage after the front and back rollers
    base_h: float = 0.030  # m, base plate under the opening: the box sits this high while it is in the jig
    feed_jitter_xy: float = 0.003  # m, uniform scatter of the blank on the feeder's forks
    feed_jitter_yaw_deg: float = 2.0  # uniform scatter of its yaw there
    feed_s: float = 0.5  # the feeder presents the next blank this long after the last box was taken away
    seat_tol: float = 0.006  # m, allowed vertical error and lateral tolerance beyond the roller clearance
    out_margin: float = 0.03  # m, a box counts as out of the jig with its centre this far beyond the base plate


@dataclass
class LayoutConfig:
    """The ALOHA bench and the blank placement."""

    table_h: float = LAYOUT["table_h"]  # bench top above the floor
    bench_length: float = LAYOUT["bench_length"]  # along x (the arms face each other along it)
    bench_width: float = LAYOUT["bench_width"]  # along y
    bench_t: float = LAYOUT["bench_t"]
    blank_x: float = LAYOUT["blank_x"]  # centre of the flat blank at reset
    blank_y: float = LAYOUT["blank_y"]
    jig_x: float = LAYOUT["jig_x"]  # centre of the jig's opening (jig setup only)
    jig_y: float = LAYOUT["jig_y"]
    feed_x: float = LAYOUT["feed_x"]  # floor centre of the blank the feeder presents (jig setup only)
    feed_y: float = LAYOUT["feed_y"]
    out_x: float = LAYOUT["out_x"]  # where the reference controller puts the erected box down (jig setup only)
    out_y: float = LAYOUT["out_y"]


@dataclass
class BoxFoldingConfig:
    box: BoxConfig = field(default_factory=BoxConfig)
    blank: BlankConfig = field(default_factory=BlankConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    jig: JigConfig = field(default_factory=JigConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def floor_z(self) -> float:
        """World z of the floor: the world origin is the bench top."""
        return -self.layout.table_h

    def jig_parameters(self) -> dict:
        """Parameters of the jig and feeder model for this box and layout (simulator-free)."""
        from deploybench.assets.fixtures.box_folding_jig.model import jig_parameters

        b, lay, j = self.box, self.layout, self.jig
        return jig_parameters(
            b.floor_l, b.floor_w, b.wall_h, b.board_t, b.lid_len, b.tuck_len,
            (lay.jig_x, lay.jig_y), (lay.feed_x, lay.feed_y),
            clearance=j.clearance, roller_r=j.roller_r, base_h=j.base_h, side_drop=j.side_drop,
        )  # fmt: skip


# Frozen evaluation protocol
PROTOCOL = {
    "id": "BoxFolding-v0/standard",
    "session_s": 300.0,  # simulated time per session: room for about four blanks at the clip's 20 s plus turnover and retries
    "public_seeds": list(range(10)),
    "hidden_seeds": "held by the maintainers (verified entries only)",
    "latency_mode": "paused_world",
    "validation_revision": "solid-flaps-retained-folds-v2",
    "unit_of_analysis": "session",  # every session counts; no best-of-N
    "aggregation": {
        "folded_per_min": "mean over sessions, 95 % bootstrap interval resampling sessions",
        "fold_rate": "pooled folded blanks over blanks that ended (folded or failed), Wilson 95 % interval",
        "time_to_fold_s": "median over the folded blanks of all sessions",
    },
    "deviations_allowed": "none for leaderboard entries; research runs must declare them in the manifest",
}

# Tool-assisted setup: a folding jig and a blank feeder on the bench. Same seeds, session length and judge; its
# results are reported on their own and never pooled with the bare bench (the default, without a level).
PROTOCOL["levels"] = {"jig": {"jig.enabled": True}}


def jig_config(task_id: str) -> BoxFoldingConfig:
    """Use the same jig setup as the registered protocol level."""
    from deploybench.tasks.common.runner import level_config

    return level_config(task_id, "jig")
