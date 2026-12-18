"""``CamshaftTending-v0``: a robot tending a camshaft line, from two steel racks onto a moving slat conveyor.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``config.PROTOCOL`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.assets``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.
"""

from deploybench.core.registry import DemoSpec
from deploybench.tasks.common import task_spec

TASK_ID = "CamshaftTending-v0"
FINGERPRINT = "sha256:6c9aa9c3f30340850b825c7f5434a1b83bfa70ec51fec164271ad77390733157"

SPEC = task_spec(
    __name__,
    id=TASK_ID,
    demos=(
        DemoSpec(
            "camshaft", "Load the camshafts onto the conveyor.", f"{__name__}.expert:make_demo_expert", event="slot"
        ),
    ),
    robots=("i2rt_yam_bimanual", "franka_panda_pair_robotiq2f85", "kuka_iiwa14_pair_robotiq2f85"),
    description=(
        "Tend a camshaft line in an automotive powertrain plant: take camshafts standing in two steel "
        "racks and lay them across the pockets of a moving slat conveyor (one pocket every 8 s; protocol levels at 10, 8 and 6 s; a pocket "
        "that leaves the robot's reach empty is lost capacity), with the two arms of a bimanual robot. "
        "The line never waits."
    ),
    config="CamshaftTaskConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="deploybench.assets.scenes.camshaft_tending.build:build_camshaft_assets",
    assets=(
        "scenes/camshaft_tending/v0",
        "fixtures/camshaft_conveyor/v0",
        "fixtures/camshaft_rack/v0",
        "fixtures/camshaft_surround/v0",
        "fixtures/robot_table/v0",
        "objects/camshaft/v0",
    ),
)
