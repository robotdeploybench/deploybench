"""Registry entry of ArtichokeLoading-v0."""

from deploybench.tasks._spec import task_spec
from deploybench.tasks.artichoke import TASK_ID

SPEC = task_spec(
    "deploybench.tasks.artichoke",
    id=TASK_ID,
    description=(
        "Load a hand-fed rotary artichoke peeler (Ferrara TSRP 16M class): seat one artichoke per hole of "
        "a continuously rotating plate (one hole every 2.20 s; protocol levels at 4.40, 2.20 and 1.47 s), taking a closed batch of 10 from a housing through a "
        "0.30 m high front window. The machine never waits; an empty hole is lost capacity. One machine, "
        "one robot."
    ),
    config="ArtichokeTaskConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    assets=(
        "scenes/artichoke_loading/v0",
        "fixtures/artichoke_peeler/v0",
        "fixtures/room_plant/v0",
        "fixtures/robot_table/v0",
        "objects/artichoke/v0",
    ),
)
