"""``BoxPacking-v0``: robot packing of retail product boxes into a corrugated shipping carton.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``protocol`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.models``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.

Source: a packing station in the Egocentric-10K factory footage (labels by Arete Robotics, Apache-2.0;
dataset ``arete-robotics/egocentric-10k-actions-sample``, episode 164). See ``docs/tasks/box-packing.md``.
"""

TASK_ID = "BoxPacking-v0"
