"""ArtichokeLoading-v0 as an RL environment: observation, action, reward, termination (no simulator)."""

from __future__ import annotations

from deploybench.tasks.artichoke import TASK_ID
from deploybench.tasks.common.envspec import ROBOT_FIELDS, EnvSpec, Field, RewardSpec

ENV_SPEC = EnvSpec(
    task_id=TASK_ID,
    observation=(
        *ROBOT_FIELDS,
        Field("plate_angle", "()", "float", "rad", "angle of the rotating plate"),
        Field("plate_moving", "()", "bool", "-", "True while the plate turns (always in continuous mode)"),
        Field("loading_hole", "()", "int", "-", "index of the hole in the loading sector"),
        Field("time_to_next_index", "()", "float", "s", "time to the next loading deadline"),
        Field("loading_station", "(3,)", "float", "m", "world centre of the loading opening"),
        Field("hole_occupancy", "(holes,)", "int", "-", "artichokes seated in each hole", privileged=True),
        Field("artichoke_pos", "(pool, 3)", "float", "m", "position of every pool artichoke", privileged=True),
        Field(
            "artichoke_quat", "(pool, 4)", "float", "-", "orientation (wxyz) of every pool artichoke", privileged=True
        ),
        Field("artichoke_active", "(pool,)", "bool", "-", "True for artichokes in play (not parked)", privileged=True),
    ),
    reward=RewardSpec(
        "Number of holes loaded during the step; no shaping.",
        plus=("hole:loaded",),
    ),
    symbols=("holes", "pool"),
)


def symbols(env) -> dict[str, int]:
    """Values of the task symbols for a built environment."""
    return {"holes": env.cfg.geom.n_holes, "pool": env.cfg.artichoke.n_pool}
