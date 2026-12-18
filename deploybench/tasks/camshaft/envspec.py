"""CamshaftTending-v0 as an RL environment: observation, action, reward, termination (no simulator)."""

from __future__ import annotations

from deploybench.tasks.camshaft import TASK_ID
from deploybench.tasks.common.envspec import ROBOT_FIELDS, EnvSpec, Field, RewardSpec

ENV_SPEC = EnvSpec(
    task_id=TASK_ID,
    observation=(
        *ROBOT_FIELDS,
        Field(
            "carrier_xy",
            "(carriers, 2)",
            "float",
            "m",
            "world (x, y) of each conveyor slat (the middle of its pockets)",
        ),
        Field("time_to_next_judgement", "()", "float", "s", "time until the next slat reaches the judging line"),
        Field("slat_parts", "(carriers,)", "int", "-", "camshaft lying on each slat (-1 none)", privileged=True),
        Field(
            "rack_stock",
            "(racks, slots)",
            "int",
            "-",
            "camshaft standing in each rack socket (-1 empty)",
            privileged=True,
        ),
        Field("part_pos", "(pool, 3)", "float", "m", "position of every pool camshaft", privileged=True),
        Field("part_quat", "(pool, 4)", "float", "-", "orientation (wxyz) of every pool camshaft", privileged=True),
        Field("part_active", "(pool,)", "bool", "-", "True for camshafts in play (not parked)", privileged=True),
    ),
    reward=RewardSpec(
        "Slats judged loaded at the judging line during the step (one camshaft seated in the slat's pockets); "
        "no shaping.",
        plus=("slot:loaded",),
    ),
    symbols=("carriers", "racks", "slots", "pool"),
)


def symbols(env) -> dict[str, int]:
    """Values of the task symbols for a built environment."""
    return {
        "carriers": env.cfg.conveyor.n_carriers,
        "racks": 2,
        "slots": env.cfg.rack.n_slots,
        "pool": env.cfg.part.n_pool,
    }
