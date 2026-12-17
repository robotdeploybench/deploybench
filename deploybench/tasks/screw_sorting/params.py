"""Parameter table of the screw-sorting reconstruction (same card format as ArtichokeLoading-v0).

Every simulated parameter carries its value, unit, source and an evidence label:
  measured   taken from the source dataset (hand-tracking data, 30 fps)
  sourced    taken from a cited document (dataset card, robot datasheet)
  derived    computed from measured and/or sourced values
  assumed    estimated by eye from the video frames (no measurement); to be replaced
  decision   a scope choice of the benchmark, not a property of the source operation

Rows that name a `field` are checked against the code defaults (``--check``), so this table and
the simulation cannot drift apart. Render the Markdown table with ``--markdown``.

Sources:
  DS   Hugging Face dataset ``aprilrobotics/sample`` (LeRobot v3.0, CC-BY-4.0), pinned revision
       73574b7088753572a29a7886efd603299daa209a. Episodes 0-2 ("Sort the screws", 37.0 s, 49.3 s and
       46.7 s at 30 fps): head and wrist pose, 21 hand keypoints per frame, a sensorised glove.
       Measured by ``deploybench.scripts.screw_study`` (needs the ``datasets`` extra and the
       downloaded files, which stay in the git-ignored ``datasets/``).
  DV   the same dataset's head-camera and wrist-camera frames, looked at by eye. Nothing cropped or
       derived from their pixels is committed.
  YAM  i2rt YAM arm, linear_4310 gripper: 95 mm opening (i2rt datasheet; measured 95.0 mm in the
       Menagerie model); bimanual station spacing 0.61 m
  MEN  MuJoCo Menagerie robot models (google-deepmind/mujoco_menagerie @ MENAGERIE_COMMIT)
  STL  handbook density of steel, 7850 kg/m^3
  ISO  DIN 912 / ISO 4762 hexagon socket head cap screw, nominal M3 dimensions
Episodes 3-5 of the dataset are a drilling task ("Tighten the screws with the drill") and are out of
scope: they are not modelled (future work).
"""

from __future__ import annotations

import sys

from deploybench.tasks import _card as card

DATASET = {
    "repo": "aprilrobotics/sample",
    "revision": "73574b7088753572a29a7886efd603299daa209a",
    "licence": "CC-BY-4.0",
    "episodes_used": (0, 1, 2),
    "episodes_out_of_scope": (3, 4, 5),
}

# Human reference for this task: the glove's hand-tracking over the three sorting episodes.
HUMAN_REFERENCE = {
    "sorted_per_min": 20.5,  # 60 / mean interval between placements (2.93 s, n = 40 intervals)
    "range": (16.6, 24.3),  # per episode
    "cycle_mean_s": 2.93,
    "cycle_median_s": 2.67,
    "cycle_p10_p90_s": (2.36, 3.75),
    "dwell_at_bin_mean_s": 0.74,
    "placements": 43,
    "method": (
        "sensorised-glove wrist tracking, 30 fps, episodes 0-2: 43 excursions of the wrist over the bin "
        "(wrist more than 0.08 m beyond the box side, at least 0.1 s); intervals between consecutive visits"
    ),
    "label": "medido",
}

ROWS = [
    # (group, name, field, value, unit, source, label, note)
    (
        "source", "Source operation", None, "sorting loose screws from a box into a 3-compartment bin", "-", "DS",
        "de fuente", "task 0 of the dataset ('Sort the screws'); one worker, bare wooden bench top",
    ),
    ("source", "Dataset licence and revision", None, "CC-BY-4.0, 73574b7088753572a29a7886efd603299daa209a", "-", "DS", "de fuente", "dataset card; attribution in docs/tasks/screw-sorting.md"),
    ("source", "Drilling episodes 3-5", None, "not modelled", "-", "DS", "decisión", "future work"),
    (
        "process", "Direction of the work", None, "box -> bin (take one part, put it into the compartment of its type)", "-",
        "DV", "supuesto",
        "the hand leaves the box with a part pinched in the fingers and returns without one; the opposite direction "
        "(bin -> box) was not ruled out by the data",
    ),
    (
        "process", "Parts per trip", None, 1, "-", "DV", "supuesto",
        "pinch aperture 1.2-2.7 cm and a single part visible in the fingers on the wrist camera",
    ),
    ("process", "Cycle time (mean interval between placements)", None, 2.93, "s", "DS", "medido", "n = 40 intervals over 3 episodes; median 2.67, p10-p90 2.36-3.75"),
    ("process", "Human rate", None, "20.5 (16.6-24.3)", "1/min", "DS", "medido", "60 / mean interval; per-episode range"),
    ("process", "Hand dwell at the bin", None, 0.74, "s", "DS", "medido", "mean over 43 placements (p10-p90 0.47-0.97 s)"),
    ("process", "Placements per compartment", None, "14 / 15 / 14", "-", "DS", "medido", "left / middle / right of the bin: the three types are equally frequent"),
    ("process", "Parts of each type in the batch", "screws.batch_per_type", 5, "-", "DS", "decisión", "15 in all, within the 13-17 placements of a source clip; equal shares follow the 14/15/14 counts; 2 (debugging) and 8 (dense) are diagnostic variants"),
    ("process", "Order of picking", None, "free", "-", "-", "decisión", "the whole batch is in the box at reset; the controller chooses"),
    ("process", "Refill", None, "none", "-", "-", "decisión", "closed batch; the source clips end after 13-17 placements"),
    ("process", "Parts in the bin at reset", None, 0, "-", "-", "decisión", "the source bin is about two thirds full; here it starts empty so that the end state shows the work"),
    ("process", "Free space between two parts put into the box", "screws.spawn_gap", 0.008, "m", "-", "decisión", "laid flat without overlap, longest first"),
    ("judge", "A part counts as sorted when it lies still in a compartment for", "judge.rest_s", 0.30, "s", "-", "decisión", "released (no robot contact), speed below 0.03 m/s, on the stock surface"),
    ("judge", "Rest speed threshold", "judge.rest_speed", 0.03, "m/s", "-", "decisión", ""),
    ("judge", "Sorted parts", None, "a judgement is withdrawn on lifting, re-grasping or leaving the compartment", "-", "-", "decisión", "the final state counts"),
    ("judge", "End of the batch", None, "every part judged or dropped (batch_done)", "-", "-", "decisión", "a dropped part is not returned"),
    ("judge", "A part loose outside box and bin is an assist after", "judge.loose_s", 1.5, "s", "-", "decisión", "at rest, not touched by the robot; the operator would pick it up"),
    ("judge", "A part below this height has fallen off the bench", "judge.fall_z", -0.10, "m", "-", "decisión", "relative to the bench top"),
    ("judge", "Wrong compartment", None, "assist (a human would have to re-sort it)", "-", "-", "decisión", "counted in assists per hour, not in sorted per minute"),
    # ---- parts
    ("parts", "Number of types", None, 3, "-", "DV", "medido", "three compartments; the source holds screws and pins, the benchmark uses three lengths of one screw"),
    ("parts", "Free bodies in the pool", "screws.per_type", 8, "per type", "-", "decisión", "24 in all: the cap on simultaneous free bodies"),
    ("parts", "Type 0, 1, 2", None, "DIN 912 M3 x 10, x 20, x 40", "mm", "ISO", "decisión", "chosen for the benchmark; the types differ in length only (overall 13, 23, 43 mm)"),
    ("parts", "Thread diameter, head diameter x height", None, "3, 5.5 x 3", "mm", "ISO", "de fuente", "nominal values of the standard"),
    ("parts", "Hexagon socket: across the flats, depth", None, "2.5, 1.3", "mm", "ISO", "de fuente", "enters the mass; drawn round"),
    ("parts", "Material density", None, 7850.0, "kg/m^3", "STL", "de fuente", "masses follow: about 1.0, 1.6 and 2.7 g"),
    ("parts", "Friction (sliding)", "screws.friction", 0.7, "-", "-", "supuesto", "steel on steel, plastic, cardboard and gripper pad; the contact uses the larger of the two geoms"),
    ("parts", "Collision shape", None, "two cylinders (shank, head)", "-", "-", "decisión", "a tiny convex mesh jitters; cylinders roll and rest cleanly"),
    # ---- bin
    ("bin", "Compartments", "bin.n_compartments", 3, "-", "DV", "medido", ""),
    ("bin", "Compartment pitch (centre to centre)", None, 0.090, "m", "DS", "medido", "k-means of the wrist's x at 43 placements: centres 0.882, 0.974, 1.061 m"),
    ("bin", "Compartment width (inside)", "bin.inner_w", 0.087, "m", "DS", "derivado", "pitch minus one 3 mm wall"),
    ("bin", "Wall thickness", "bin.wall", 0.003, "m", "-", "supuesto", ""),
    ("bin", "Depth (outside)", "bin.depth", 0.190, "m", "DV", "supuesto", "about 1.7 compartment widths in the head-camera frames"),
    ("bin", "Back wall height", "bin.h_back", 0.115, "m", "DV", "supuesto", "side walls slope down to the front lip"),
    ("bin", "Front lip height", "bin.lip_h", 0.050, "m", "DV", "supuesto", "the real bin has a sloped label panel"),
    ("bin", "Compartment floor above the bench", "bin.fill_h", 0.040, "m", "DV", "supuesto", "the height of the stock in the source bin, kept as the floor of the empty compartment"),
    ("bin", "Screw type of each compartment (from -y)", "bin.kinds", (2, 1, 0), "-", "DV", "decisión", "long, medium, short: the order of the source's long, middle and short parts; shown by the label pictogram"),
    # ---- box
    ("box", "Cardboard box inside (x towards the bin, y)", None, "0.200 x 0.220", "m", "DS", "supuesto", "hand-dwell spread in the box 0.11 x 0.15 m; the hand fits with room to spare. The head-camera frames show a smaller, taller carton (about 0.10 m across, by eye against the compartment pitch); kept larger for the two arms (open question)"),
    ("box", "Box inside length", "box.inner_x", 0.200, "m", "DS", "supuesto", ""),
    ("box", "Box inside width", "box.inner_y", 0.220, "m", "DS", "supuesto", ""),
    ("box", "Wall height", "box.height", 0.085, "m", "DV", "supuesto", ""),
    ("box", "Height of the wall on the operator's side", "box.notch_height", 0.045, "m", "-", "decisión", "access notch: the operator reaches over it; keeps the arms clear of the wall"),
    ("box", "Wall thickness", "box.wall", 0.004, "m", "-", "supuesto", "single-wall cardboard"),
    ("box", "Floor top above the bench", "box.floor_h", 0.004, "m", "-", "supuesto", ""),
    # ---- layout
    ("layout", "Box to bin distance (centres)", None, 0.22, "m", "DS", "derivado", "the hand dwell positions in box and bin are 0.21 m apart (box mean y -0.207 m, bin y about 0); 0.22 m here, as far as both arms reach"),
    ("layout", "Bench", None, "0.80 x 1.30 x 0.035", "m", "-", "decisión", "wooden top flush with the station deck; its real size is not known"),
    ("layout", "Bench depth", "bench.depth", 0.80, "m", "-", "decisión", ""),
    ("layout", "Bench width", "bench.width", 1.30, "m", "-", "decisión", ""),
    ("layout", "Bench thickness", "bench.thickness", 0.035, "m", "-", "decisión", ""),
    ("layout", "Bench height (top above the floor)", "bench.height", 0.90, "m", "-", "decisión", "equal to the robot station's height"),
    ("layout", "Bench near edge (abuts the station deck)", "layout.bench_front", 0.30, "m", "-", "decisión", "world frame, x away from the robot"),
    ("layout", "Box centre x", "layout.box_x", 0.46, "m", "-", "decisión", ""),
    ("layout", "Box centre y", "layout.box_y", 0.0, "m", "-", "decisión", ""),
    ("layout", "Bin centre x", "layout.bin_x", 0.68, "m", "-", "decisión", ""),
    ("layout", "Bin centre y", "layout.bin_y", 0.0, "m", "-", "decisión", ""),
    ("layout", "Robot station height", "layout.table_h", 0.90, "m", "-", "decisión", "T-slot aluminium frame, as in ArtichokeLoading-v0"),
    ("layout", "Robot station deck width", "layout.table_w", 0.92, "m", "-", "decisión", ""),
    ("layout", "Robot station deck depth", "layout.table_d", 0.36, "m", "-", "decisión", ""),
    ("layout", "Robot station deck thickness", "layout.table_t", 0.04, "m", "-", "decisión", ""),
    ("layout", "Robot station deck front edge", "layout.table_front", 0.30, "m", "-", "decisión", ""),
    # ---- robot
    ("robot", "Reference robot", None, "i2rt_yam_bimanual", "-", "YAM, MEN", "de fuente", "two arms 0.61 m apart, 95 mm grippers"),
    ("robot", "Control rate", None, 20, "Hz", "-", "decisión", "TCP-pose actions, mink IK, joint speeds capped per card"),
    # ---- physics
    ("physics", "Settling of the initial parts", "screws.settle_s", 0.8, "s", "-", "decisión", "initial parts settle in the box during reset, outside session time"),
    ("physics", "Time step", None, 0.005, "s", "-", "decisión", "4 mm parts need a finer step than the artichokes' 0.01 s; implicitfast, elliptic cones, impratio 10, 5 noslip iterations"),
    # ---- scene
    ("scene", "Scene content", None, "floor, robot station, bench, box, bin, parts, robot", "-", "-", "decisión", "only what the robot touches or sees (D-031); the worker, the glove and the room are not modelled"),
    ("scene", "Appearance (textures, lights, colours)", None, "artistic, not measured", "-", "DV", "decisión", "colour families judged by eye against the head-camera frames; no pixels from the footage are used"),
    ("protocol", "Evaluation sessions (public split)", None, "10 batches, at most 180 s each, seeds 0-9", "-", "-", "decisión", "frozen in protocol.py; hidden seeds held by the maintainers"),
    ("fidelity", "Sim-to-real validation", None, "none", "-", "-", "decisión", "a human demonstration is a rate reference only; there is no real-robot anchor"),
]  # fmt: skip


def check() -> int:
    from deploybench.tasks.screw_sorting.config import ScrewSortingConfig

    return card.check_rows(ROWS, ScrewSortingConfig())


def markdown() -> str:
    return card.markdown_table(ROWS)


if __name__ == "__main__":
    sys.exit(card.cli(check, markdown))
