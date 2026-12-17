"""Registry entry of BoxFolding-v0."""

from deploybench.tasks._spec import task_spec
from deploybench.tasks.box_folding import TASK_ID

SPEC = task_spec(
    "deploybench.tasks.box_folding",
    id=TASK_ID,
    description=(
        "Autonomous folding of a flat die-cut cardboard box by two robot arms on a bench (ALOHA or "
        "YAM). Raise the walls, tuck both inner leaves and release the stable open box on the bench."
    ),
    config="BoxFoldingConfig",
    requires=("mujoco", "mink"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="build_assets",
    assets=(
        "scenes/box_folding/v0",
        "fixtures/box_folding_bench/v0",
        "fixtures/box_folding_jig/v0",
        "fixtures/box_folding_workshop/v0",
        "objects/folding_box/v0",
    ),
)
