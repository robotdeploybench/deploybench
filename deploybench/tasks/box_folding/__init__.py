"""``BoxFolding-v0``: Autonomous folding of a flat die-cut cardboard box by an ALOHA-style bimanual robot (two ViperX 300 6DOF arms), reference video datasets/aloha_box_folding/reference.mp4

Definition (simulator-free): ``config``, ``params`` (evidence card), ``config.PROTOCOL`` (frozen evaluation protocol),
``metrics`` (summary from the event log), ``envspec`` (observation, action, reward). Reusable models and their
versioned assets live in ``deploybench.assets``. The simulator implementation runs on the backend layer
(``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.
"""

from deploybench.core.registry import DemoSpec
from deploybench.tasks.common import task_spec

TASK_ID = "BoxFolding-v0"
FINGERPRINT = "sha256:def7c1598594e29fcfc621d891075163c830207f8c0bb43ffd97051845897448"

SPEC = task_spec(
    __name__,
    id=TASK_ID,
    demos=(
        DemoSpec("box_folding", "Fold the box.", f"{__name__}.expert:make_expert"),
        DemoSpec(
            "box_folding_jig",
            "Fold the box using the jig.",
            f"{__name__}.expert_jig:make_expert",
            configure=f"{__name__}.config:jig_config",
        ),
    ),
    robots=("aloha_bimanual", "i2rt_yam_bimanual"),
    description=(
        "Autonomous folding of a flat die-cut cardboard box by two robot arms on a bench (ALOHA or "
        "YAM). Raise the walls, tuck both inner leaves and release the stable open box on the bench."
    ),
    config="BoxFoldingConfig",
    requires=("mujoco", "mink"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="deploybench.assets.scenes.box_folding.build:build_assets",
    assets=(
        "scenes/box_folding/v0",
        "fixtures/box_folding_bench/v0",
        "fixtures/box_folding_jig/v0",
        "fixtures/box_folding_workshop/v0",
        "objects/folding_box/v0",
    ),
)
