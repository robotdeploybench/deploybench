"""``BoxPacking-v0``: robot packing of retail product boxes into a corrugated shipping carton.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``config.PROTOCOL`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.assets``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.

Source: a packing station in the Egocentric-10K factory footage (labels by Arete Robotics, Apache-2.0;
dataset ``arete-robotics/egocentric-10k-actions-sample``, episode 164). See ``deploybench/tasks/box_packing/README.md``.
"""

from deploybench.core.registry import DemoSpec
from deploybench.tasks.common import task_spec

TASK_ID = "BoxPacking-v0"
FINGERPRINT = "sha256:be611ee59797440bba310ae22cdeb3ec1ea3f206d15cc064bea2b741f5a53448"

SPEC = task_spec(
    __name__,
    id=TASK_ID,
    demos=(
        DemoSpec("box_packing", "Pack the green boxes into the open carton.", f"{__name__}.expert:make_demo_expert"),
    ),
    robots=("i2rt_yam_bimanual", "franka_fr3_duo_robotiq2f85", "ur5e_pair_robotiq2f85"),
    description=(
        "Pack retail product boxes into an open corrugated shipping carton at a packing bench: take flat "
        "boxes one at a time from the two supply blocks of 24, lay them flat and aligned in the carton (four layers); "
        "the task ends when the 48 boxes are in. Source: factory footage, "
        "Egocentric-10K (Apache-2.0). One station, one robot."
    ),
    config="BoxPackingTaskConfig",
    requires=("mujoco", "mink"),
    status="in-development",  # dimensions are assumptions and the scripted reference is a first version
    asset_builder="deploybench.assets.scenes.box_packing.build:build_assets",
    assets=(
        "scenes/box_packing/v0",
        "fixtures/packing_bench/v0",
        "fixtures/shipping_carton/v0",
        "fixtures/packing_hall/v0",
        "fixtures/robot_table/v0",
        "objects/product_box/v0",
    ),
)
