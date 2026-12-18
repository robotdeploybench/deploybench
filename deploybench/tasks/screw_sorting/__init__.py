"""``ScrewSorting-v0``: robot sorting of loose fasteners from a box into a three-compartment bin.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``config.PROTOCOL`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.assets``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.

Source: a human with a sensorised glove sorting screws (Hugging Face dataset ``aprilrobotics/sample``,
CC-BY-4.0, revision 73574b7088753572a29a7886efd603299daa209a); see ``deploybench/tasks/screw_sorting/README.md``.
"""

from deploybench.core.registry import DemoSpec
from deploybench.tasks.common import task_spec

TASK_ID = "ScrewSorting-v0"
FINGERPRINT = "sha256:b1bf76a2743df5b7c1303a002dca5d60cf25ad8bcf0cdaab2c895d8419cb72ed"

SPEC = task_spec(
    __name__,
    id=TASK_ID,
    demos=(
        DemoSpec(
            "screw_sorting", "Sort the screws by length into the matching bins.", f"{__name__}.expert:make_demo_expert"
        ),
    ),
    robots=("i2rt_yam_bimanual",),
    description=(
        "Sort a batch of 15 screws: take parts one at a time out of a cardboard box and put each into the "
        "compartment of its length (DIN 912 M3 x 10, 20, 40) of an empty three-compartment bin on a bench. "
        "Reconstructed from a worker's glove-tracked demonstration (human reference about 20 parts/min). "
        "Nothing sets the pace; the headline is the fraction of the batch that ends in the right compartment."
    ),
    config="ScrewSortingConfig",
    requires=("mujoco", "mink", "trimesh"),
    status="in-development",  # until the scripted reference is reliable
    asset_builder="deploybench.assets.scenes.screw_sorting.build:build_screw_sorting_assets",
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
