"""Parameter table of the box-packing reconstruction.

Every simulated parameter carries its value, unit, source and an evidence label (same labels as the
artichoke card, kept in the project's language):
  measured   taken from the source footage with a metric reference (none exists here: the clips are
             fisheye, with no ruler, so nothing in this table carries this label)
  sourced    taken from a cited document (dataset card, robot datasheet)
  derived    computed from labelled values (here: hand-scale estimates, see below)
  assumed    used when no source is available
  decision   a scope or modelling choice of the benchmark, not a property of the station

Rows that name a `field` are checked against the code defaults (`--check`).

Sources (dataset `arete-robotics/egocentric-10k-actions-sample`, pinned revision
e251c42f13086b9eb3b42e412974d2e87adf25b9, Apache-2.0; video by Build AI, labels by Arete Robotics; the
videos are 640x360 fisheye at 15 fps with no metric scale, the labels are automatic):
  E164  episode 164, "place product boxes into cardboard shipping box" (200 frames in the label table, 13.3 s):
        THE reference clip. What is picked, how it lies, the carton, the layout and the order come from it.
        Read by eye from frames; nothing is reproduced.
  E160, E163  episodes 160 and 163 (same worker and station, "place red item into cardboard box", "place
        product boxes into cardboard box"): used only to cross-check cycle time and variability and to see the
        empty carton and the pile at the start of the operation. They never change what the task is.
  DS164  the dataset's own labels of episode 164: 3D hand keypoints (metric only under the assumption of an
        average hand size), pinch distance, caption and sub-steps (machine-written, unchecked)
  DS    the same labels for the cross-check episodes E160 and E163
  YAM   i2rt YAM arm and its linear_4310 gripper (95 mm opening); bimanual station spacing 0.61 m
  MEN   MuJoCo Menagerie robot models (google-deepmind/mujoco_menagerie @ MENAGERIE_COMMIT)
No factory, plant or worker identity is recorded, and nothing derived from the footage's pixels is stored.
"""

from __future__ import annotations

import sys

from deploybench.tasks import _card as card

# Human reference for this task: read from episode 164, cross-checked on 160 and 163 (low evidence).
HUMAN_REFERENCE = {
    "boxes_per_min": 40.0,
    "range": (25.0, 50.0),
    "method": (
        "E164 (13.3 s): about 5 single boxes put into the carton in the last 6 s (about 1.2 s each, counted by "
        "eye at 4-6 frames/s), after about 3 s moving a row of 5 at once and a short turn away from the carton; "
        "whole-clip average about 0.8 boxes/s including the row. Cross-check: automatic grasp-onset intervals "
        "(thumb-index pinch labels, noisy) have a median of 3.3 s in E164 (5 onsets), 1.4 s in E160, 1.1 s in E163"
    ),
    "label": "supuesto",
}

ROWS = [
    # (group, name, field, value, unit, source, label, note)
    (
        "task",
        "Operation",
        None,
        "pack retail boxes into a carton",
        "-",
        "E164, DS164",
        "derivado",
        "E164 caption: 'place product boxes into cardboard shipping box'; machine-written sub-steps: pick up boxes "
        "from the table, place boxes into the carton, adjust boxes inside it; E160 and E163 show the same worker repeating it",
    ),
    (
        "task",
        "Granularity of the benchmark unit",
        None,
        "one box per pick",
        "-",
        "-",
        "decisión",
        "the worker moves a row of 5 with both hands and also single boxes; a parallel-jaw robot takes one",
    ),
    (
        "task",
        "Pace of the station",
        None,
        "pull-driven (nothing waits for the robot, nothing hurries it)",
        "-",
        "E164",
        "derivado",
        "no machine or conveyor is visible in the clips; throughput is the headline, against the human reference",
    ),
    (
        "box",
        "Product box width (across)",
        "box.width",
        0.045,
        "m",
        "E164, DS164",
        "derivado",
        "E164: a row of 5 held by both hands, wrists 0.28 m apart (median, hand-scale metric; DS164 hand size 7.2 cm "
        "wrist to knuckle against the labeller's 8 cm): about 0.045 m each. The footage shows touching boxes; the "
        "benchmark spaces them (supply.pitch)",
    ),
    (
        "box",
        "Product box length",
        "box.length",
        0.185,
        "m",
        "E164",
        "supuesto",
        "E164: length/width about 4.3 in a near-top-down frame (fisheye, no ruler); long axis away from the operator",
    ),
    (
        "box",
        "Product box thickness",
        "box.thickness",
        0.028,
        "m",
        "E164",
        "supuesto",
        "E164: flat retail sleeve with a green tray at one end, seen edge-on in the hand",
    ),
    ("box", "Product box mass", "box.mass_kg", 0.100, "kg", "-", "supuesto", "retail pack with a small product"),
    (
        "box",
        "Friction (box on box, box on bench, box on pad)",
        "box.friction",
        0.5,
        "-",
        "-",
        "supuesto",
        "cardboard/laminate/rubber range 0.4-0.7",
    ),
    (
        "box",
        "Pose at rest",
        None,
        "flat on its broad face, long axis away from the operator, green tray end towards the operator",
        "-",
        "E164",
        "derivado",
        "E164 (and E163 at the start): rows and pile show the tray ends on the operator's side; the judge checks the long axis, not the end",
    ),
    (
        "box",
        "Boxes in the pool (free bodies)",
        "box.n_pool",
        50,
        "-",
        "-",
        "decisión",
        "48 of the batch + 2 spare; keeps contact physics light",
    ),
    (
        "supply",
        "Supply layout (per arm)",
        None,
        "4 across x 1 long x 6 high",
        "-",
        "E164",
        "decisión",
        "E164 shows one pile of boxes on the table to the worker's left, rows side by side several layers high (E163 "
        "shows the same pile); the benchmark gives each arm its own block beside the carton so the arms never reach over each other",
    ),
    (
        "supply",
        "Boxes per supply block",
        "supply.cols",
        4,
        "-",
        "-",
        "decisión",
        "columns across the width; layers below",
    ),
    ("supply", "Layers per supply block", "supply.layers", 6, "-", "-", "decisión", ""),
    (
        "supply",
        "Pitch across the width",
        "supply.pitch",
        0.070,
        "m",
        "-",
        "decisión",
        "25 mm gaps between boxes so that parallel-jaw fingers fit; the footage shows boxes touching (departure)",
    ),
    (
        "supply",
        "Delay before removed boxes come back",
        "supply.restock_s",
        4.0,
        "s",
        "-",
        "supuesto",
        "a human puts back what they removed; nothing else arrives",
    ),
    (
        "supply",
        "Scatter of boxes in a block",
        "supply.jitter_xy",
        0.003,
        "m",
        "-",
        "decisión",
        "seed-dependent initial state, with +-2 deg of yaw",
    ),
    (
        "carton",
        "Carton inner size across the boxes' width",
        "carton.inner_y",
        0.41,
        "m",
        "E164",
        "supuesto",
        "6 boxes at 60 mm pitch plus 32.5 mm to each wall (the back of a finger needs about 25 mm); the footage shows about 6 touching boxes across",
    ),
    ("carton", "Boxes across the width", "carton.cols", 6, "-", "E164", "decisión", "each arm fills three"),
    (
        "carton",
        "Pitch of the boxes across the width",
        "carton.pitch",
        0.060,
        "m",
        "-",
        "decisión",
        "15 mm gaps for the fingers; the footage shows boxes touching (departure)",
    ),
    (
        "carton",
        "Carton inner size along the boxes' length",
        "carton.inner_x",
        0.44,
        "m",
        "E164",
        "supuesto",
        "two box lengths end to end plus 70 mm of slack (in the footage the boxes lie with their length away from the operator)",
    ),
    (
        "carton",
        "Carton wall height",
        "carton.wall_h",
        0.12,
        "m",
        "E164",
        "supuesto",
        "holds four layers with 8 mm to spare",
    ),
    ("carton", "Carton wall thickness", "carton.wall_t", 0.004, "m", "-", "supuesto", "double-wall board"),
    ("carton", "Carton inner floor thickness", "carton.floor_t", 0.004, "m", "-", "supuesto", ""),
    (
        "carton",
        "Flap length (visual only)",
        "carton.flap_m",
        0.135,
        "m",
        "E164",
        "supuesto",
        "the flaps are open in the clips; they do not collide in the simulation",
    ),
    (
        "carton",
        "Layers",
        "carton.layers",
        4,
        "-",
        "E164, E163",
        "supuesto",
        "E164 shows a first layer of boxes standing in the carton and more added on it; E163 starts with an empty carton",
    ),
    (
        "carton",
        "Boxes that fill a carton",
        "carton.capacity",
        48,
        "-",
        "-",
        "decisión",
        "4 layers x 6 across x 2 end to end: full to just under the rim",
    ),
    (
        "carton",
        "Episode end after the carton is full",
        "carton.finish_s",
        2.0,
        "s",
        "-",
        "decisión",
        "one batch, one carton (maintainer's choice; the worker in the clips goes on with more cartons)",
    ),
    (
        "judging",
        "Flat tolerance (thin axis from vertical)",
        "judge.flat_tol_deg",
        12.0,
        "deg",
        "-",
        "decisión",
        "",
    ),
    (
        "judging",
        "Alignment tolerance (long axis about vertical)",
        "judge.yaw_tol_deg",
        12.0,
        "deg",
        "-",
        "decisión",
        "the long axis must run along the carton's long axis",
    ),
    (
        "judging",
        "Packed: rest hold time",
        "judge.pack_hold_s",
        0.5,
        "s",
        "-",
        "decisión",
        "valid pose at rest and free of robot contact this long, including after a re-grasp",
    ),
    ("judging", "Rework delay (invalid box at rest in carton)", "judge.rework_s", 4.0, "s", "-", "decisión", "assist"),
    (
        "judging",
        "Spill delay (loose box on bench/station)",
        "judge.loose_recycle_s",
        3.0,
        "s",
        "-",
        "decisión",
        "assist",
    ),
    ("judging", "Drop delay (box on the floor)", "judge.drop_recycle_s", 1.0, "s", "-", "decisión", "assist"),
    (
        "layout",
        "Robot station",
        None,
        "T-slot aluminium frame, deck 0.92 x 0.36 m at 0.90 m",
        "-",
        "-",
        "decisión",
        "shared with ArtichokeLoading-v0 (any robot card mounts on it)",
    ),
    (
        "layout",
        "Backdrop (walls, steel racking, cartons and baskets)",
        None,
        "visual only, 1.5 m or more from the arms",
        "-",
        "E164, E163",
        "decisión",
        "E164/E163 show racks, baskets and walls behind the table; they never collide and do not change the dynamics "
        "(tested), so camera views have a plausible background",
    ),
    (
        "layout",
        "Bench height (top flush with the station top)",
        "layout.table_h",
        0.90,
        "m",
        "E164",
        "supuesto",
        "standing packing bench; footage gives no scale",
    ),
    (
        "layout",
        "Bench top",
        "layout.bench_width",
        1.30,
        "m",
        "-",
        "decisión",
        "width along y; depth 0.70 m, near edge 0.34 m from the station origin",
    ),
    (
        "layout",
        "Carton centre (x)",
        "layout.carton_x",
        0.57,
        "m",
        "-",
        "decisión",
        "within reach of both arms, carton halves one per arm",
    ),
    (
        "layout",
        "Supply centre offset (y)",
        "layout.supply_y",
        0.445,
        "m",
        "-",
        "decisión",
        "one supply on each side of the carton (left arm +y, right arm -y)",
    ),
    (
        "robot",
        "Reference robot",
        None,
        "i2rt YAM bimanual",
        "-",
        "YAM, MEN",
        "de fuente",
        "two 6-axis arms 0.61 m apart, 95 mm gripper opening; joint-speed cap 2.0 rad/s per card",
    ),
    (
        "human",
        "Human packing pace",
        None,
        "~40 (25-50)",
        "1/min",
        "E164, E160, E163, DS164, DS",
        "supuesto",
        "low evidence, see HUMAN_REFERENCE.method; the worker's rows of 5 are faster per box",
    ),
    (
        "human",
        "Hands in the source clips",
        None,
        "both, often one hand per box",
        "-",
        "DS164, DS",
        "derivado",
        "hand-presence labels: left 81 %, right 93 % of frames in E164 (E160: 56/84 %, E163: 82/77 %)",
    ),
    (
        "plant",
        "Surroundings in the benchmark scene",
        None,
        "not modelled",
        "-",
        "-",
        "decisión",
        "the worker, red tube, tape dispenser, baskets, racks and other stations do not change the robot's "
        "task (D-031)",
    ),
    (
        "physics",
        "Time step",
        None,
        0.005,
        "s",
        "-",
        "decisión",
        "at 0.01 s the contact time constant cannot go below 20 ms and the pads rang up to 5 mm into a held box "
        "(measured); implicitfast, elliptic cones, impratio 10, 10 noslip iterations, island sleeping; hard pad "
        "contact (shared gripper finish)",
    ),
    (
        "fidelity",
        "Sim-to-real validation",
        None,
        "none",
        "-",
        "-",
        "decisión",
        "no metric scale in the footage; dimensions are assumptions until the station is measured",
    ),
    (
        "protocol",
        "Evaluation sessions (public split)",
        None,
        "10 sessions, seeds 0-9, 600 s limit",
        "-",
        "-",
        "decisión",
        "frozen in protocol.py",
    ),
]


def check() -> int:
    from deploybench.tasks.box_packing.config import BoxPackingTaskConfig

    return card.check_rows(ROWS, BoxPackingTaskConfig())


def markdown() -> str:
    return card.markdown_table(ROWS)


if __name__ == "__main__":
    sys.exit(card.cli(check, markdown))
