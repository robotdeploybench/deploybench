"""BoxPacking-v0 as an RL environment: observation, action, reward, termination (no simulator)."""

from __future__ import annotations

from deploybench.tasks.box_packing import TASK_ID
from deploybench.tasks.common.envspec import ROBOT_FIELDS, EnvSpec, Field, RewardSpec

ENV_SPEC = EnvSpec(
    task_id=TASK_ID,
    observation=(
        *ROBOT_FIELDS,
        Field("carton_present", "()", "bool", "-", "True: the one carton of the episode stays in the packing spot"),
        Field("carton_count", "()", "int", "-", "boxes counted as packed in the present carton"),
        Field("box_pos", "(pool, 3)", "float", "m", "position of every pool box", privileged=True),
        Field("box_quat", "(pool, 4)", "float", "-", "orientation (wxyz) of every pool box", privileged=True),
        Field("box_active", "(pool,)", "bool", "-", "True for boxes in play (not parked)", privileged=True),
    ),
    reward=RewardSpec(
        "Boxes newly packed minus boxes that lose their released, stable placement during the step.",
        plus=("packed",),
        minus=("unpacked",),
    ),
    symbols=("pool",),
    termination="2 s after the carton holds the 48 boxes of the batch",
)


def symbols(env) -> dict[str, int]:
    """Values of the task symbols for a built environment."""
    return {"pool": env.cfg.box.n_pool}
