"""ScrewSorting-v0 as an RL environment: observation, action, reward, termination (no simulator)."""

from __future__ import annotations

from deploybench.tasks.common.envspec import ROBOT_FIELDS, EnvSpec, Field, RewardSpec
from deploybench.tasks.screw_sorting import TASK_ID

ENV_SPEC = EnvSpec(
    task_id=TASK_ID,
    observation=(
        *ROBOT_FIELDS,
        Field("screw_pos", "(pool, 3)", "float", "m", "position of every pool part", privileged=True),
        Field("screw_quat", "(pool, 4)", "float", "-", "orientation (wxyz) of every pool part", privileged=True),
        Field("screw_kind", "(pool,)", "int", "-", "type of every pool part", privileged=True),
        Field("screw_active", "(pool,)", "bool", "-", "True for parts in play (not parked)", privileged=True),
        Field(
            "screw_region",
            "(pool,)",
            "int",
            "-",
            "0 box, 1 compartment, 2 bench, 3 air, 4 fallen, -1 parked",
            privileged=True,
        ),  # fmt: skip
        Field("compartment_xy", "(compartments, 2)", "float", "m", "world (x, y) of each compartment's middle"),
        Field("compartment_kind", "(compartments,)", "int", "-", "the part type each compartment takes"),
        Field("box_xy", "(2,)", "float", "m", "world (x, y) of the supply box"),
    ),
    reward=RewardSpec(
        "Parts judged correctly sorted during the step, minus one per correct part removed again; no shaping.",
        plus=("sorted:correct",),
        minus=("removed:correct",),
    ),
    termination="once every screw has been judged or dropped",
    symbols=("pool", "compartments"),
)


def symbols(env) -> dict[str, int]:
    """Values of the task symbols for a built environment."""
    return {"pool": env.cfg.screws.n_pool, "compartments": len(env.cfg.screws.types)}
