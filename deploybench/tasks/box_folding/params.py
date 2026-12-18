"""Evidence card of BoxFolding-v0: every number of the task with its source and an evidence label.

Sources (one line each, see ``docs/guide/development.md#add-a-task`` stage 0):
  VID   reference.mp4 (``datasets/aloha_box_folding/``, git-ignored): an ALOHA-style bimanual robot folding a flat
        die-cut cardboard box on a butcher-block bench, 960x540, 24 fps, 48.4 s. Measured by hand-assisted frame study
        (``STUDY.md`` next to it, not committed): 0.5 s time grid, pinhole fit to the T-slot frame and the arm bases.
        The licence and provenance of the clip are not known to this repository; no frame, crop or texture derived
        from its pixels is stored, no text, logo or person is reproduced.
  MEN   MuJoCo Menagerie ``aloha/`` (Trossen Robotics, BSD-3-Clause) at MENAGERIE_COMMIT: arms, table size, frame
  BOX   the box generator's own table (``assets/objects/folding_box/model.PARAMETER_TABLE``): rows below named ``box.*``
  DEC   benchmark decision
Labels: ``measured`` taken from the source (relative to the scene's known sizes, not metric ground truth),
``sourced`` taken from a model file, datasheet or standard, ``assumed`` estimated without a source, ``decision`` a benchmark choice,
``derived`` computed from others.
"""

from __future__ import annotations

import sys

from deploybench.assets.objects.folding_box.model import PARAMETER_TABLE
from deploybench.tasks.common import card

# Human reference. The video has no human run: the lower bound is an assumption (a person folds a mailer-type blank
# into an open box with tucked tabs in about 8-15 s). The robot of the clip needs 18-22 s from first motion to an
# erected open box (VID); turnover is the pause between two blanks in the benchmark (``blank.gap_s``).
HUMAN_REFERENCE = {
    "fold_s": 11.5,
    "range_s": (8.0, 15.0),
    "turnover_s": 8.0,
    "method": "assumed: no human data in the video; 8-15 s for an open mailer-type box, midpoint 11.5 s; low evidence",
    "label": "assumed",
}

_LABEL = {"measured-in-video": "measured", "standard-value": "sourced", "assumed": "assumed"}

# the box rows come from the generator's own table, so the two never disagree about values
_BOX_ROWS = [
    ("box", name, f"box.{name}", value, unit, "BOX", _LABEL[tag], note)
    for name, value, unit, tag, note in PARAMETER_TABLE
    if name != "folded_angle"
]

ROWS = [
    # (group, name, field, value, unit, source, label, note)
    *_BOX_ROWS,
    (
        "blank",
        "Pre-creased mailer",
        "blank.video_start",
        True,
        "-",
        "DEC",
        "decision",
        "FEFCO 0427 bare bench: back wall standing, front at 60-80 degrees, sides flat",
    ),
    ("blank", "Position jitter", "blank.jitter_xy", 0.02, "m", "DEC", "decision", "seeded scatter of the flat blank"),
    ("blank", "Yaw jitter", "blank.jitter_yaw_deg", 10.0, "deg", "DEC", "decision", "seeded scatter of the yaw"),
    (
        "blank",
        "Operator turnover",
        "blank.gap_s",
        8.0,
        "s",
        "DEC",
        "decision",
        "pause between a blank leaving and the next",
    ),
    (
        "blank",
        "Timeout",
        "blank.timeout_s",
        90.0,
        "s",
        "DEC",
        "decision",
        "the video's robot stalls after about 20 s; 4x",
    ),
    ("blank", "Settle steps", "blank.settle_steps", 100, "-", "DEC", "decision", "before t = 0"),
    ("judge", "Target", "judge.target", "open", "-", "VID", "decision", "the lid is never closed in the clip"),
    ("judge", "Hold time", "judge.hold_s", 1.0, "s", "VID", "decision", "STUDY.md proposal"),
    ("judge", "Floor tilt", "judge.floor_tilt_deg", 20.0, "deg", "VID", "decision", "STUDY.md proposal"),
    ("judge", "Floor height tolerance", "judge.floor_z_tol", 0.01, "m", "DEC", "decision", "not held in the air"),
    (
        "judge",
        "Start angle",
        "judge.start_rad",
        0.35,
        "rad",
        "DEC",
        "decision",
        "rise above the angle the blank was put down at",
    ),
    ("judge", "Wall down angle", "judge.down_rad", 1.05, "rad", "DEC", "decision", "60 deg, hysteresis of side_up"),
    (
        "judge",
        "Touch gap",
        "judge.touch_gap_s",
        1.0,
        "s",
        "DEC",
        "decision",
        "new touch after this long without contact",
    ),
    ("judge", "Drop time", "judge.drop_recycle_s", 1.0, "s", "DEC", "decision", "on the floor this long is dropped"),
    (
        "judge",
        "Work area half x",
        "judge.stray_half_x",
        0.40,
        "m",
        "MEN",
        "decision",
        "inside the arm bases at x = +/-0.469",
    ),
    ("judge", "Work area half y", "judge.stray_half_y", 0.34, "m", "MEN", "decision", "bench half width 0.38"),
    ("judge", "Stray time", "judge.stray_s", 3.0, "s", "DEC", "decision", "outside the work area this long"),
    ("judge", "Removal delay", "judge.remove_s", 2.0, "s", "DEC", "decision", "folded box stays this long"),
    (
        "layout",
        "Bench top above floor",
        "layout.table_h",
        0.9,
        "m",
        "DEC",
        "decision",
        "Menagerie's table is 0.75 m. The benchmark bench is 0.9 m high.",
    ),
    (
        "layout",
        "Bench length (x)",
        "layout.bench_length",
        1.21,
        "m",
        "MEN",
        "sourced",
        "aloha/scene.xml: table 1.21 x 0.76 x 0.75; VID bench and frame consistent with it",
    ),
    ("layout", "Bench width (y)", "layout.bench_width", 0.76, "m", "MEN", "sourced", "same"),
    ("layout", "Bench top thickness", "layout.bench_t", 0.04, "m", "DEC", "assumed", "butcher block"),
    (
        "layout",
        "Blank x",
        "layout.blank_x",
        0.0,
        "m",
        "VID",
        "measured",
        "centred between the arms +/-0.03 m (pinhole fit)",
    ),
    (
        "layout",
        "Blank y",
        "layout.blank_y",
        -0.17,
        "m",
        "VID",
        "measured",
        "0.15 m on the camera side of the base line (pinhole fit)",
    ),
    ("jig", "Tool-assisted setup", "jig.enabled", False, "-", "DEC", "decision", "off by default; protocol level jig"),
    (
        "jig",
        "Roller clearance",
        "jig.clearance",
        0.003,
        "m",
        "DEC",
        "assumed",
        "floor edge to roller, all round; no real jig measured",
    ),
    ("jig", "Side roller drop", "jig.side_drop", 0.012, "m", "DEC", "decision", "corner clearance during the press"),
    ("jig", "Roller radius", "jig.roller_r", 0.008, "m", "DEC", "assumed", "no real jig measured"),
    (
        "jig",
        "Base plate height",
        "jig.base_h",
        0.030,
        "m",
        "DEC",
        "assumed",
        "the box sits this high while in the jig",
    ),
    (
        "jig",
        "Feeder position jitter",
        "jig.feed_jitter_xy",
        0.003,
        "m",
        "DEC",
        "decision",
        "a magazine holds the blank",
    ),
    (
        "jig",
        "Feeder yaw jitter",
        "jig.feed_jitter_yaw_deg",
        2.0,
        "deg",
        "DEC",
        "decision",
        "a magazine holds the blank",
    ),
    ("jig", "Feed time", "jig.feed_s", 0.5, "s", "DEC", "assumed", "next blank on the forks after the box was taken"),
    (
        "jig",
        "Seat tolerance",
        "jig.seat_tol",
        0.006,
        "m",
        "DEC",
        "decision",
        "vertical tolerance and extra lateral clearance for centered seating",
    ),
    (
        "jig",
        "Out-of-jig margin",
        "jig.out_margin",
        0.03,
        "m",
        "DEC",
        "decision",
        "beyond the base plate, to count as folded",
    ),
    ("layout", "Jig centre x", "layout.jig_x", 0.0, "m", "DEC", "decision", "between the arms"),
    (
        "layout",
        "Jig centre y",
        "layout.jig_y",
        -0.10,
        "m",
        "DEC",
        "decision",
        "leaves room in front for the finished box",
    ),
    ("layout", "Feeder blank centre x", "layout.feed_x", 0.0, "m", "DEC", "decision", "between the arms"),
    (
        "layout",
        "Feeder blank centre y",
        "layout.feed_y",
        0.29,
        "m",
        "DEC",
        "decision",
        "behind the jig, clear of the standing lid",
    ),
    (
        "layout",
        "Output spot x",
        "layout.out_x",
        0.0,
        "m",
        "DEC",
        "decision",
        "where the reference controller puts the box",
    ),
    (
        "layout",
        "Output spot y",
        "layout.out_y",
        -0.29,
        "m",
        "DEC",
        "decision",
        "in front of the jig, inside the work area",
    ),
    (
        "robot",
        "Arm base separation",
        None,
        "0.938",
        "m",
        "MEN",
        "sourced",
        "left/base_link x = -0.469, right x = +0.469, y = -0.019, z = 0.02",
    ),
    (
        "robot",
        "Finger opening",
        None,
        "58.6",
        "mm",
        "MEN",
        "sourced",
        "tip spheres at ctrl 0.037; the video's gripper rail is 12 cm (software range 0.4-7.4 cm)",
    ),
    (
        "camera",
        "cam_front position",
        None,
        "(0, -0.51, 0.27)",
        "m",
        "VID",
        "measured",
        "+/-0.10 m each, low evidence (pinhole fit to the frame and base positions)",
    ),
    (
        "camera",
        "cam_front pitch / fovy",
        None,
        "22 deg down / 64 deg",
        "-",
        "VID",
        "measured",
        "+/-8 deg and +/-15 deg, low evidence",
    ),
    ("human", "Fold time of a person", None, "11.5 (8-15)", "s", "VID", "assumed", "no human data in the video"),
    (
        "video",
        "Robot: first motion to erected open box",
        None,
        "18-22",
        "s",
        "VID",
        "measured",
        "0.5 s grid; one failed attempt of 6 s inside it; the lid is never closed",
    ),
]


def check() -> int:
    from deploybench.tasks.box_folding.config import BoxFoldingConfig

    return card.check_rows(ROWS, BoxFoldingConfig())


def markdown() -> str:
    return card.markdown_table(ROWS)


if __name__ == "__main__":
    sys.exit(card.cli(check, markdown))
