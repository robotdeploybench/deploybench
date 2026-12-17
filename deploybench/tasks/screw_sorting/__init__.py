"""``ScrewSorting-v0``: robot sorting of loose fasteners from a box into a three-compartment bin.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``protocol`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.models``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.

Source: a human with a sensorised glove sorting screws (Hugging Face dataset ``aprilrobotics/sample``,
CC-BY-4.0, revision 73574b7088753572a29a7886efd603299daa209a); see ``docs/tasks/screw-sorting.md``.
"""

TASK_ID = "ScrewSorting-v0"
