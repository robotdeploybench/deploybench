"""``ArtichokeLoading-v0``: robot loading of a hand-fed rotary artichoke peeler (one machine).

Definition (simulator-free): ``config``, ``params`` (evidence card), ``config.PROTOCOL`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.assets``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.
"""

from deploybench.core.registry import DemoSpec
from deploybench.tasks.common import task_spec

TASK_ID = "ArtichokeLoading-v0"
FINGERPRINT = "sha256:d56d6ba7234337f726208bd2b086fa5f592836019220a198f41af8acfff6fb96"

SPEC = task_spec(
    __name__,
    id=TASK_ID,
    demos=(
        DemoSpec(
            "artichoke",
            "Load the artichokes into the empty holes.",
            f"{__name__}.planner:make_expert",
            configure="deploybench.evaluation.orders:preview_config",
            event="hole",
        ),
    ),
    robots=("i2rt_yam_bimanual",),
    description=(
        "Load a hand-fed rotary artichoke peeler (Ferrara TSRP 16M class): seat one artichoke per hole of "
        "a continuously rotating plate (one hole every 2.20 s; protocol levels at 4.40, 2.20 and 1.47 s), taking a closed batch of 10 from a housing through a "
        "0.30 m high front window. The machine never waits; an empty hole is lost capacity. One machine, "
        "one robot."
    ),
    config="ArtichokeTaskConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="deploybench.assets.scenes.artichoke_loading.build:build_assets",
    assets=(
        "scenes/artichoke_loading/v0",
        "fixtures/artichoke_peeler/v0",
        "fixtures/room_plant/v0",
        "fixtures/robot_table/v0",
        "objects/artichoke/v0",
    ),
)
