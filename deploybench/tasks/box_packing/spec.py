"""Registry entry of BoxPacking-v0."""

from deploybench.tasks._spec import task_spec
from deploybench.tasks.box_packing import TASK_ID

SPEC = task_spec(
    "deploybench.tasks.box_packing",
    id=TASK_ID,
    description=(
        "Pack retail product boxes into an open corrugated shipping carton at a packing bench: take flat "
        "boxes one at a time from the two supply blocks of 24, lay them flat and aligned in the carton (four layers); "
        "the task ends when the 48 boxes are in. Source: factory footage, "
        "Egocentric-10K (Apache-2.0). One station, one robot."
    ),
    config="BoxPackingTaskConfig",
    requires=("mujoco", "mink"),
    status="in-development",  # dimensions are assumptions and the scripted reference is a first version
    asset_builder="build_assets",
    assets=(
        "scenes/box_packing/v0",
        "fixtures/packing_bench/v0",
        "fixtures/shipping_carton/v0",
        "fixtures/packing_hall/v0",
        "fixtures/robot_table/v0",
        "objects/product_box/v0",
    ),
)
