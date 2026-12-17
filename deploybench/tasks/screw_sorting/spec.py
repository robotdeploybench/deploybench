"""Registry entry of ScrewSorting-v0."""

from deploybench.tasks._spec import task_spec
from deploybench.tasks.screw_sorting import TASK_ID

SPEC = task_spec(
    "deploybench.tasks.screw_sorting",
    id=TASK_ID,
    description=(
        "Sort a batch of 15 screws: take parts one at a time out of a cardboard box and put each into the "
        "compartment of its length (DIN 912 M3 x 10, 20, 40) of an empty three-compartment bin on a bench. "
        "Reconstructed from a worker's glove-tracked demonstration (human reference about 20 parts/min). "
        "Nothing sets the pace; the headline is the fraction of the batch that ends in the right compartment."
    ),
    config="ScrewSortingConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="deploybench.scripts.build_screw_sorting_assets:build_screw_sorting_assets",
    assets=(
        "scenes/screw_sorting/v0",
        "fixtures/sorting_bin/v0",
        "fixtures/carton/v0",
        "fixtures/workbench/v0",
        "fixtures/room_workshop/v0",
        "fixtures/robot_table/v0",
        "objects/screws/v0",
    ),
)
