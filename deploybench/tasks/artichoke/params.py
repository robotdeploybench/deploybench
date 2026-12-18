"""Parameter table of the artichoke-loading reconstruction.

Every simulated parameter carries its value, unit, source and an evidence label:
  measured   taken from the plant video (frame-accurate study)
  sourced    taken from a cited document (spec sheet, regulation, vendor case study)
  derived    computed from measured and/or sourced values
  assumed    used when no source is available; to be replaced when plant data arrive
  decision   a scope choice of the benchmark, not a property of the plant

Rows that name a `field` are checked against the code defaults (`--check`), so this table and
the simulation cannot drift apart. Render the Markdown table with `--markdown`.

Sources:
  V    plant video (user recording, 2026-11-24, 27.7 s; a second clip is a crop of it, t2 = t1 + 10.58 s)
  TSRP Ferrara TSRP 16M product page (web.archive.org 2020-11-30): intermittent motion,
       3,000 pieces/h, 1 operator, 16 clamps, 1450x2070x2460 mm, 1000 kg, 35-100 mm
  CASE Ferrara case history on a Peruvian artichoke canner that runs TSRP 16M machines; the
       operator shirts in V carry the same canner's logo (plant name withheld here, D-024)
  FES  Festo case study Ref_Ferrara_en (c. 2002): 154 cm disc, 20 clamps, 5,000/h (older DTRP/20M)
  PGI  Alcachofa de Tudela PGI specification (2023): 60-70 mm, 110-120 g; canning stem < 5 cm
  GOM  Gomez peeler dealer listing: 35 pieces/min, 55-90 mm
  YAM  i2rt YAM arm, linear_4310 gripper: 95 mm opening (i2rt datasheet; measured 95.0 mm in the
       Menagerie model); bimanual station spacing 0.61 m (i2rt station model)
  MEN  MuJoCo Menagerie robot models (google-deepmind/mujoco_menagerie @ MENAGERIE_COMMIT)
"""

from __future__ import annotations

import math
import sys

from deploybench.tasks.common import card

# Human reference for this task: frame-accurate count on the plant video.
HUMAN_REFERENCE = {
    "loads_per_min": 49.0,
    "range": (43.0, 55.0),
    "machine_holes_per_min": 54.8,  # index interval 1.095 s
    "method": "plant video, 25 fps, 9 index events verified frame by frame; 7-9 of 9 holes left filled",
    "label": "measured",
}

ROWS = [
    # (group, name, field, value, unit, source, label, note)
    (
        "machine",
        "Machine model class",
        None,
        "Ferrara TSRP 16M",
        "-",
        "CASE, TSRP, V",
        "sourced",
        "identified: case history (same canner) + holed flat plate + intermittent motion + closed housing in V",
    ),
    (
        "machine",
        "Holes in the loading plate",
        "geom.n_holes",
        16,
        "-",
        "TSRP",
        "sourced",
        "the video never shows the whole plate",
    ),
    ("machine", "Hole pitch on the ring", None, 0.145, "m", "V", "measured", "112 px at ~1.3 mm/px; range 0.125-0.170"),
    ("machine", "Hole ring radius", "geom.hole_ring_radius", 0.37, "m", "V, TSRP", "derived", "16 x 0.145 / 2 pi"),
    ("machine", "Plate radius", "geom.plate_radius", 0.44, "m", "-", "assumed", "ring + 0.07 m"),
    ("machine", "Plate thickness", "geom.plate_thickness", 0.012, "m", "-", "assumed", ""),
    (
        "machine",
        "Hole opening (countersink ring) diameter",
        "geom.funnel_top_d",
        0.092,
        "m",
        "V",
        "measured",
        "70-72 px; range 0.078-0.108",
    ),
    (
        "machine",
        "Seat (centring cone) bottom diameter",
        "geom.funnel_bot_d",
        0.034,
        "m",
        "-",
        "assumed",
        "clearance for stems, below the smallest head diameter",
    ),
    (
        "machine",
        "Seat depth",
        "geom.funnel_depth",
        0.053,
        "m",
        "-",
        "assumed",
        "assumed to centre the stem and recess roughly half the head; plant footage suggests 30-50 % protruding",
    ),
    (
        "machine",
        "Plate top above the operator's floor",
        "geom.plate_top_h",
        0.90,
        "m",
        "V",
        "measured",
        "0.90 +- 0.07 (operator height 1.65-1.75 m assumed)",
    ),
    (
        "machine",
        "Drum height (plate -> pile tray floor)",
        "geom.drum_height",
        0.095,
        "m",
        "V",
        "measured",
        "visible drum band 95 mm (80-115)",
    ),
    ("machine", "Tray lip height", "geom.tray_lip_h", 0.045, "m", "V", "measured", "lip-to-plate 0.14 m minus drum"),
    (
        "machine",
        "Drum radius",
        "geom.drum_radius",
        0.30,
        "m",
        "V, TSRP photo",
        "derived",
        "holes sit just outside the drum",
    ),
    (
        "machine",
        "Pile tray radius",
        "geom.tray_radius",
        0.32,
        "m",
        "V, TSRP photo",
        "derived",
        "inside the hole ring: the tray edge does not overhang the holes (vendor photo)",
    ),
    (
        "machine",
        "Pile tray motion",
        "geom.tray_mode",
        "fixed",
        "-",
        "V",
        "measured",
        "no rotation: <=1 px in 0.5 s, <=3 px in 2.5 s (Q-13 note: the user expected it to rotate)",
    ),
    (
        "machine",
        "Access slot height (tray floor -> housing edge)",
        "geom.slot_h",
        0.345,
        "m",
        "-",
        "decision",
        "maintainer: 0.300 m clear above the 0.045 m sill for robot access; video estimate was 0.145 m from tray floor",
    ),
    ("machine", "Access slot half width", "geom.slot_half_w", 0.37, "m", "V", "assumed", "from image proportions"),
    ("machine", "Housing front (from plate axis)", "geom.housing_front_x", 0.31, "m", "V", "assumed", ""),
    ("machine", "Housing half width", "geom.housing_half_w", 0.50, "m", "V, TSRP", "assumed", ""),
    (
        "machine",
        "Housing front panel height above the slot",
        "geom.housing_h",
        0.22,
        "m",
        "-",
        "decision",
        "retain roof height while enlarging window",
    ),
    (
        "machine",
        "Cabinet front / back / side (from axis)",
        None,
        "0.50 / 0.70 / 0.60",
        "m",
        "TSRP",
        "assumed",
        "TSRP overall 1450 x 2070 x 2460 mm incl. control box",
    ),
    (
        "machine",
        "Index period",
        "machine.index_period_s",
        2.20,
        "s",
        "-",
        "decision",
        "official level L2, 50 % of the plant speed; 1.70 rpm, 27.3 holes/min",
    ),
    (
        "machine",
        "Protocol levels (time per hole)",
        None,
        "L1 4.40 / L2 2.20 / L3 1.47",
        "s",
        "V",
        "decision",
        "25 / 50 / 75 % of the plant speed (D-040): 0.85 / 1.70 / 2.55 rpm, 13.6 / 27.3 / 40.8 holes/min; "
        "same seeds, batch and session length at every level, each reported on its own",
    ),
    (
        "machine",
        "Index period in the plant",
        None,
        1.10,
        "s",
        "V",
        "measured",
        "n = 8 intervals, mean 1.095, SD 0.05 (TSRP spec 3,000/h = 1.2 s); 3.41 rpm",
    ),
    (
        "machine",
        "Index motion time",
        "machine.index_move_s",
        0.45,
        "s",
        "V",
        "measured",
        "optional indexed mode only: 0.40-0.48 (n = 6); dwell 0.65 s; continuous default has no dwell",
    ),
    (
        "machine",
        "Plate motion",
        "machine.plate_motion",
        "continuous",
        "-",
        "-",
        "decision",
        "maintainer: constant rotation; optional 'indexed' preserves the video-derived dwell",
    ),
    (
        "machine",
        "Continuous loading deadline",
        None,
        "half a hole pitch after alignment",
        "-",
        "-",
        "decision",
        "first at 1.10 s, then every 2.20 s; judge the departing hole before switching the loading target",
    ),
    (
        "machine",
        "Indexed mode motion law",
        None,
        "cycloidal",
        "-",
        "-",
        "assumed",
        "optional mode only; continuous mode has no dwell",
    ),
    ("machine", "Index direction", None, "operator's left -> right", "-", "V", "measured", ""),
    (
        "machine",
        "Machine waits for the operator?",
        None,
        "no",
        "-",
        "V",
        "measured",
        "plate moves with the hand still in the hole (6/6); empty holes leave on schedule (2/9)",
    ),
    ("machine", "Holes from loading to discharge", "machine.discharge_steps", 8, "-", "-", "assumed", ""),
    (
        "machine",
        "Index drive stiffness kp / kv / armature",
        None,
        "4e5 / 8.5e3 / 40",
        "SI",
        "-",
        "assumed",
        "cam indexer, critically damped: < 0.05 deg error over the dwell; the robot cannot hold or drag the plate",
    ),
    (
        "artichoke",
        "Caliber range",
        None,
        "0.055-0.090",
        "m",
        "GOM, TSRP, PGI",
        "sourced",
        "TSRP accepts 35-100 mm; canning calibres 55-90 mm",
    ),
    (
        "artichoke",
        "Caliber mean / SD (truncated normal)",
        "artichoke.d_mean",
        0.068,
        "m",
        "PGI",
        "assumed",
        "PGI typical 60-70 mm; SD 8 mm assumed",
    ),
    (
        "artichoke",
        "Mass at 65 mm",
        "artichoke.mass_ref_g",
        115.0,
        "g",
        "PGI",
        "sourced",
        "110-120 g at 60-70 mm; scaled with D^3 (assumed)",
    ),
    ("artichoke", "Head height / diameter", None, "1.00-1.15", "-", "-", "assumed", "no source found"),
    (
        "artichoke",
        "Stem length left on the head",
        None,
        "0.015-0.040",
        "m",
        "PGI",
        "assumed",
        "PGI canning raw material: stem < 5 cm",
    ),
    ("artichoke", "Friction coefficient", "artichoke.friction", 0.8, "-", "-", "assumed", ""),
    (
        "artichoke",
        "Seated orientation",
        None,
        "head up, stem down",
        "-",
        "V",
        "measured",
        "acceptance optional (require_upright, Q-15)",
    ),
    (
        "judge",
        "Release gate: head untouched by the robot before a deadline",
        "artichoke.release_untouched_s",
        0.25,
        "s",
        "-",
        "decision",
        "a hole counts only if no robot body touched its head in the last 0.25 s before the deadline (else missed, event "
        "key held); holding one head over the moving hole was paid on about 45 of 49 deadlines before the gate; at 0.25 s "
        "the expert lost 11 of 31 loads, the ones it still touched; None or 0 disables",
    ),
    (
        "supply",
        "Batch: heads in the housing at reset",
        "artichoke.pile_init",
        10,
        "-",
        "-",
        "decision",
        "closed batch for a controlled task (D-039); the plant and the vendor photo show a multi-layer heap",
    ),
    (
        "supply",
        "Heap the chute maintains (0 = no resupply)",
        "artichoke.pile_target",
        0,
        "-",
        "-",
        "decision",
        "closed batch (D-039): lost and loaded heads are not replaced",
    ),
    (
        "supply",
        "Chute drop point, machine-local x'",
        "artichoke.supply_x",
        0.19,
        "m",
        "-",
        "decision",
        "within the arms' reach (the housing inlet at 0.08 m is deeper); used by the sustained setup",
    ),
    (
        "supply",
        "Spawn sector half angle about the loading front",
        "artichoke.pile_sector_deg",
        55.0,
        "deg",
        "-",
        "decision",
        "the tray does not turn: the batch starts where the window gives access, from radius pile_r_min = 0.13 m out",
    ),
    (
        "supply",
        "Reach at the start: head centres this far to the front of the tray centre",
        "artichoke.pile_min_front_x",
        0.13,
        "m",
        "-",
        "decision",
        "world x <= 0.72 m, the scripted expert's picking depth; heads settling deeper are dropped again before t = 0",
    ),
    (
        "supply",
        "Chute delivery rate while the pile is short (unused with a closed batch)",
        "artichoke.supply_rate_per_s",
        2.0,
        "1/s",
        "-",
        "assumed",
        "overhead conveyor + yellow sock (V); rate not measured",
    ),
    (
        "robot",
        "Reference robot",
        None,
        "two i2rt YAM arms (linear_4310 gripper) on the robot station, 0.61 m apart (Menagerie)",
        "-",
        "MEN, YAM",
        "decision",
        "95 mm opening: heads > ~88 mm (~0.3 % of the caliber distribution) cannot be grasped",
    ),
    (
        "station",
        "Robot station table top above the floor",
        "layout.table_h",
        0.90,
        "m",
        "V",
        "decision",
        "generic robot station: table flush with the machine deck at the loading-plate height, machine-side edge "
        "0.05 m from the cabinet, where the operator stands; robots mount on it per card",
    ),
    (
        "station",
        "Robot station table top width (along the machine front)",
        "layout.table_w",
        0.92,
        "m",
        "-",
        "decision",
        "only what the bases need: the YAM pair (0.61 m apart, 0.81 m over their base plates) plus 0.05 m each side",
    ),
    (
        "station",
        "Robot station table top depth (towards the machine)",
        "layout.table_d",
        0.36,
        "m",
        "-",
        "decision",
        "three flat 40 x 120 profiles with collision geometry for the deck, 40x40 legs and rails",
    ),
    ("station", "Robot station table top thickness", "layout.table_t", 0.04, "m", "-", "decision", ""),
    (
        "station",
        "Robot station machine-side edge to the cabinet front",
        "station_gap",
        0.05,
        "m",
        "-",
        "decision",
        "puts the station origin 0.85 m from the plate axis (layout.station_x_local), where the operator stands (V)",
    ),
    (
        "robot",
        "Controller joint-speed limit (reference robot)",
        None,
        "2.0 rad/s",
        "-",
        "-",
        "assumed",
        "i2rt publishes no joint-speed limit for the YAM; 2.0 rad/s is a conservative cap",
    ),
    (
        "plant",
        "Line of identical machines, one operator each",
        None,
        "yes",
        "-",
        "V",
        "measured",
        "the benchmark models ONE machine (reduced problem, D-027); every machine is the same task",
    ),
    (
        "plant",
        "Operator platform",
        None,
        "none",
        "-",
        "V",
        "measured",
        "not visible in V; vendor photos show an optional platform",
    ),
    (
        "plant",
        "Plant surroundings in the benchmark scene",
        None,
        "not modelled",
        "-",
        "-",
        "decision",
        "walls, overhead conveyor and chutes, floor flume, crates, bins and neighbouring machines do not change "
        "the robot's task (D-031); supply is modelled at the housing inlet",
    ),
    (
        "human",
        "Operator loading rate",
        None,
        "~49 (43-55)",
        "1/min",
        "V",
        "measured",
        "7-9 of 9 holes filled in 9.9 s",
    ),
    ("human", "Hand press on the seated artichoke", None, "0.74-1.2", "s", "V", "measured", ""),
    (
        "fidelity",
        "Sim-to-real validation",
        None,
        "visual comparison only",
        "-",
        "V",
        "measured",
        "side-by-side views vs plant video (compare_views.py); no real-robot anchor yet",
    ),
    (
        "protocol",
        "Evaluation sessions (public split)",
        None,
        "batch 10 x 120 s; sustained 10 x 600 s; seeds 0-9",
        "-",
        "-",
        "decision",
        "frozen in protocol.py; hidden seeds held by the maintainers",
    ),
    ("human", "Vendor rating, 1 operator", None, "3,000/h (50/min)", "-", "TSRP", "sourced", ""),
]


def check() -> int:
    from deploybench.tasks.artichoke.config import ArtichokeTaskConfig

    return card.check_rows(ROWS, ArtichokeTaskConfig())


def markdown() -> str:
    return card.markdown_table(ROWS)


def graspable_share(d_mean=0.068, d_sd=0.008, lo=0.055, hi=0.090, wmax=0.078) -> float:
    phi = lambda x: 0.5 * (1 + math.erf((x - d_mean) / (d_sd * math.sqrt(2))))  # noqa: E731
    return (phi(min(wmax, hi)) - phi(lo)) / (phi(hi) - phi(lo))


if __name__ == "__main__":
    sys.exit(card.cli(check, markdown))
