"""Parameter table of the camshaft-tending reconstruction.

Every simulated parameter carries its value, unit, source and an evidence label (the same labels
as the artichoke card):
  measured   taken from the source video
  sourced    taken from a cited document
  derived    computed from measured and/or sourced values
  assumed    used when no source is available; to be replaced when plant data arrive
  decision   a scope choice of the benchmark, not a property of the plant

Rows that name a `field` are checked against the code defaults (`--check`), so this table and
the simulation cannot drift apart. Render the Markdown table with `--markdown`.

Sources:
  V    one promotional video of unknown licence, 31 s, 704x396, 10 fps (read only, never
       redistributed; no frame or pixel is in this repository). A montage of a humanoid robot
       doing industrial jobs; the first ~4.8 s are the camshaft scene and carry a "10X" overlay:
       they are shown at ten times real speed (real time = video time x 10). The video has no
       metric scale and names no plant; it is described here as "an automotive powertrain plant".
  YAM  i2rt YAM arm, linear_4310 gripper: 95 mm opening, bimanual station spacing 0.61 m
  TYP  typical passenger-car camshaft proportions (length 0.35-0.55 m, journals 25-30 mm)
"""

from __future__ import annotations

import sys

from deploybench.tasks.common import card

# No human was timed: the video shows a robot. The only time scale is the speed overlay.
HUMAN_REFERENCE = {
    "loaded_per_min": None,
    "method": (
        "none: the source shows a humanoid robot, not a person. One rack-to-bed transfer is visible, "
        "at least 4.8 s of video = at least 48 s of real time at the 10X overlay"
    ),
    "label": "measured",
}

ROWS = [
    # (group, name, field, value, unit, source, label, note)
    (
        "source",
        "Operation",
        None,
        "tending a camshaft line: take camshafts out of steel racks and lay them across the pockets of a slat conveyor",
        "-",
        "V",
        "measured",
        "the first ~4.8 s of the clip; later clips (a yellow cage with wheels and orange bins at 5X, bag and box "
        "handling at 2X) are other tasks and are not modelled",
    ),
    (
        "source",
        "Direction of the work",
        None,
        "racks (supply) to conveyor",
        "-",
        "V",
        "measured",
        "the robot pulls a shaft upright out of a cage behind it, carries it hanging, turns and lays it in the "
        "empty pocket next to the filled ones; the run of filled pockets grows by one",
    ),
    (
        "source",
        "Speed correction",
        None,
        "10X overlay: real time = video time x 10",
        "-",
        "V",
        "measured",
        "the scene lasts ~4.8 s of video, i.e. ~48 s of real time",
    ),
    (
        "source",
        "Visible transfer cycle",
        None,
        ">= 48 (one transfer seen; n = 1)",
        "s",
        "V",
        "measured",
        "no repeat is visible, so no cycle time can be read",
    ),
    (
        "source",
        "Parts on the bed",
        None,
        "lying side by side across the bed, axes parallel, evenly spaced, one per pocket, stepped end on the far "
        "side (the robot's)",
        "-",
        "V",
        "measured",
        "empty pockets at one end, filled ones beyond; every shaft has its stepped end on the same side",
    ),
    (
        "source",
        "Parts in the racks",
        None,
        "upright in tall blue steel cages with black liners, taken out upwards",
        "-",
        "V",
        "measured",
        "how they are held inside the cage is not resolvable; the stand modelled here is a decision",
    ),
    (
        "source",
        "Bed motion",
        None,
        "not resolvable (the shafts already on the bed do not move between frames over 4 s of video = 40 s real)",
        "-",
        "V",
        "measured",
        "so the bed looks stationary or slower than ~1 pitch per 40 s; the moving line is a benchmark choice",
    ),
    (
        "source",
        "Grasp seen",
        None,
        "one hand around the part, part carried hanging; the other arm free",
        "-",
        "V",
        "measured",
        "grasp point and part count per trip are not resolvable",
    ),
    (
        "line",
        "Line period (one pocket passes the judging line)",
        "line.period_s",
        8.0,
        "s",
        "-",
        "decision",
        "not measurable in the clip; 8 s (7.5/min) is the official level L2, a little faster than the scripted "
        "reference sustains (about one part every 9 s)",
    ),
    (
        "line",
        "Protocol levels (time per pocket)",
        None,
        "L1 10 s, L2 8 s (official, default), L3 6 s",
        "-",
        "-",
        "decision",
        "same seeds and session length at every level, each reported on its own",
    ),
    (
        "judging",
        "Warm-up not scored (line time)",
        None,
        "21.5 s",
        "-",
        "-",
        "decision",
        "pockets that cross the judging line before a first part can be on them",
    ),
    (
        "line",
        "Slat pitch (part spacing)",
        "conveyor.pitch",
        0.075,
        "m",
        "V, TYP",
        "assumed",
        "spacing of the shafts is about twice their lobe width in the clip",
    ),
    (
        "line",
        "Slats in the loop",
        "conveyor.n_carriers",
        14,
        "-",
        "-",
        "decision",
        "1.05 m of chain",
    ),
    (
        "line",
        "Judging line (conveyor frame x', upstream of the downstream end)",
        "line.judge_x",
        0.44,
        "m",
        "-",
        "decision",
        "just past the reach of both arms: a pocket crossing it empty is missed, the line does not wait",
    ),
    (
        "line",
        "Slat length across the line",
        "conveyor.slat_len",
        0.54,
        "m",
        "TYP",
        "assumed",
        "a part is up to 0.50 m long",
    ),
    (
        "line",
        "Slat top height above the floor",
        "conveyor.slat_top",
        0.8535,
        "m",
        "-",
        "decision",
        "46.5 mm under the station deck, so a part's axis is 20 mm below the robot's table plane",
    ),
    (
        "judging",
        "Seated: part centre to pocket centre along the line",
        "seat.tol_line",
        0.015,
        "m",
        "-",
        "decision",
        "a part astride two pockets is not seated (pitch 75 mm)",
    ),
    (
        "judging",
        "Seated: part centre to pocket centre along the part axis",
        "seat.tol_axis",
        0.030,
        "m",
        "-",
        "decision",
        "both end journals in their pockets",
    ),
    (
        "judging",
        "Seated: axis height from its seated value",
        "seat.tol_z",
        0.006,
        "m",
        "-",
        "decision",
        "in the V pockets",
    ),
    ("judging", "Seated: axis to the pocket axis", "seat.tol_deg", 8.0, "deg", "-", "decision", "across the line"),
    (
        "judging",
        "Seated: collar end towards the robot side",
        "seat.collar_to_robot",
        True,
        "-",
        "V",
        "measured",
        "all shafts on the clip's bed have their stepped end on the same side; a wrong end is mis-seated",
    ),
    (
        "part",
        "Part length",
        "part.tail_neg",
        (0.035, 0.055),
        "m",
        "TYP",
        "assumed",
        "length = 4 x 0.084 + tails = 0.416-0.466 m (typical 0.35-0.55 m)",
    ),
    ("part", "Tail on the collar side", "part.tail_pos", (0.045, 0.075), "m", "TYP", "assumed", ""),
    (
        "part",
        "Journal radius",
        "part.journal_r",
        (0.0140, 0.0150),
        "m",
        "TYP",
        "assumed",
        "28-30 mm journals; lobes: base circle 33 mm, nose 45 mm, 12 mm thick, 8 lobes in pairs",
    ),
    (
        "part",
        "Mass at the reference length",
        "part.mass_ref_g",
        1100.0,
        "g",
        "TYP",
        "assumed",
        "an assembled or hollow-cast shaft; scaled with length (about 1.0-1.15 kg)",
    ),
    ("part", "Reference length for the mass", "part.l_ref", 0.45, "m", "TYP", "assumed", ""),
    (
        "part",
        "Friction coefficient of the part",
        "part.friction",
        0.5,
        "-",
        "-",
        "assumed",
        "oiled steel on plastic pockets; the gripper pad's own friction (1.0) applies at the jaws",
    ),
    (
        "part",
        "Pool size",
        "part.n_pool",
        30,
        "-",
        "-",
        "decision",
        "free bodies: 14 slats + 2 racks x 5 sockets + spares",
    ),
    (
        "part",
        "Part numbers (types in the pool)",
        "part.n_types",
        4,
        "-",
        "-",
        "decision",
        "parts of one type are identical and share their model files; real lines run a few variants",
    ),
    (
        "rack",
        "Sockets per rack",
        "rack.n_slots",
        5,
        "-",
        "-",
        "decision",
        "one row along the open front of the cage, within the reach of the arm on that side",
    ),
    (
        "rack",
        "Socket pitch",
        "rack.slot_pitch",
        0.08,
        "m",
        "-",
        "assumed",
        "room for the open gripper between two standing parts",
    ),
    (
        "rack",
        "Lean of a standing part",
        "rack.lean_deg",
        8.0,
        "deg",
        "-",
        "decision",
        "released 0.1–1.1 degrees forward of the rods to settle against them, foot against a V stop",
    ),
    (
        "rack",
        "Bay floor above the floor",
        "rack.deck_h",
        0.835,
        "m",
        "-",
        "decision",
        "the middle journal of a standing part is about 1.07 m above the floor, where the arms reach a level grasp",
    ),
    (
        "supply",
        "A rack is low below this many standing parts",
        "supply.refill_below",
        2,
        "-",
        "-",
        "decision",
        "its empty sockets are then refilled off-scene (the clip shows several cages; their exchange is not shown)",
    ),
    (
        "supply",
        "Refill delay after a rack went low",
        "supply.restock_s",
        15.0,
        "s",
        "-",
        "decision",
        "and only once no robot body is within the clearance of the rack's footprint and no stray part lies in it",
    ),
    ("supply", "Refill clearance around a rack", "supply.clearance_m", 0.15, "m", "-", "decision", ""),
    (
        "robot",
        "Robot",
        None,
        "two i2rt YAM arms on the T-slot station",
        "-",
        "YAM",
        "decision",
        "not the humanoid of the clip; arms reach ~0.67 m at table height",
    ),
    (
        "robot",
        "Pocket centres (world x)",
        "layout.conveyor_x",
        0.62,
        "m",
        "-",
        "decision",
        "within the reach of both arms with the tool pitched 80 degrees",
    ),
    (
        "robot",
        "Station-side rack centre (world x; the other rack mirrors it across the line)",
        "layout.rack_x",
        0.29,
        "m",
        "-",
        "decision",
        "racks beside each other at the upstream end, one on each side of the line, one per arm (maintainer's layout; "
        "the clip's racks stand behind the humanoid)",
    ),
    ("robot", "Rack centres (world y, negated: upstream)", "layout.rack_y", 0.88, "m", "-", "decision", ""),
    (
        "plant",
        "Plant surroundings in the benchmark scene",
        None,
        "a hall drawn by code after the clip's setting (floor lines, bollards, shelving, columns, cabinets, "
        "overhead services)",
        "-",
        "-",
        "decision",
        "visual only (no collision), artistic, not measured; nothing sampled from the footage",
    ),
    (
        "fidelity",
        "Sim-to-real validation",
        None,
        "none",
        "-",
        "V",
        "measured",
        "geometry read from proportions only; appearance is artistic",
    ),
    (
        "protocol",
        "Evaluation sessions (public split)",
        None,
        "10 x 600 s, seeds 0-9",
        "-",
        "-",
        "decision",
        "frozen in protocol.py; hidden seeds held by the maintainers",
    ),
]


def check() -> int:
    from deploybench.tasks.camshaft.config import CamshaftTaskConfig

    return card.check_rows(ROWS, CamshaftTaskConfig())


def markdown() -> str:
    return card.markdown_table(ROWS)


if __name__ == "__main__":
    sys.exit(card.cli(check, markdown))
