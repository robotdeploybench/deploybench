"""BoxFolding-v0 as an RL environment: observation, action, reward, termination (no simulator)."""

from __future__ import annotations

from deploybench.tasks.box_folding import TASK_ID
from deploybench.tasks.common.envspec import ROBOT_FIELDS, EnvSpec, Field, RewardSpec

ENV_SPEC = EnvSpec(
    task_id=TASK_ID,
    observation=(
        *ROBOT_FIELDS,
        Field("blank_xy", "(2,)", "float", "m", "world (x, y) of the spot where a new flat blank is put down"),
        Field(
            "box_present",
            "()",
            "bool",
            "-",
            "True while a blank is on the bench (False while the operator brings the next)",
            privileged=True,
        ),
        Field("box_pos", "(3,)", "float", "m", "world position of the floor panel's centre", privileged=True),
        Field(
            "box_quat",
            "(4,)",
            "float",
            "-",
            "orientation (wxyz) of the floor panel; its z axis is the inside face",
            privileged=True,
        ),
        Field(
            "panel_pos",
            "(7, 3)",
            "float",
            "m",
            "world centre of every panel, order floor, end_pos, end_neg, front, back, lid, tuck",
            privileged=True,
        ),
        Field("panel_quat", "(7, 4)", "float", "-", "orientation (wxyz) of every panel, same order", privileged=True),
        Field(
            "crease_angle",
            "(6,)",
            "float",
            "rad",
            "angle of each crease (0 flat, pi/2 standing), order end_pos, end_neg, front, back, lid, tuck",
            privileged=True,
        ),
        Field("crease_locked", "(6,)", "bool", "-", "snap lock of each crease engaged (same order)", privileged=True),
        Field(
            "box_progress",
            "()",
            "float",
            "-",
            "mean of the six crease angles clipped to 0..pi/2, over pi/2",
            privileged=True,
        ),
    ),
    reward=RewardSpec(
        "+1 per locked, tucked box released on the bench for 1 s. Lose that point if disturbed before removal.",
        plus=("folded",),
        minus=("fold_lost",),
    ),
)


def symbols(env) -> dict[str, int]:
    """Values of the task symbols for a built environment (none: the box has a fixed layout)."""
    return {}
