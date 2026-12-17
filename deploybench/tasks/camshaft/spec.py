"""Registry entry of CamshaftTending-v0."""

from deploybench.tasks._spec import task_spec
from deploybench.tasks.camshaft import TASK_ID

SPEC = task_spec(
    "deploybench.tasks.camshaft",
    id=TASK_ID,
    description=(
        "Tend a camshaft line in an automotive powertrain plant: take camshafts standing in two steel "
        "racks and lay them across the pockets of a moving slat conveyor (one pocket every 8 s; protocol levels at 10, 8 and 6 s; a pocket "
        "that leaves the robot's reach empty is lost capacity), with the two arms of a bimanual robot. "
        "The line never waits."
    ),
    config="CamshaftTaskConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="build_camshaft_assets",
    assets=(
        "scenes/camshaft_tending/v0",
        "fixtures/camshaft_conveyor/v0",
        "fixtures/camshaft_rack/v0",
        "fixtures/camshaft_surround/v0",
        "fixtures/robot_table/v0",
        "objects/camshaft/v0",
    ),
)
