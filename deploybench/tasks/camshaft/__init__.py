"""``CamshaftTending-v0``: a robot tending a camshaft line, from two steel racks onto a moving slat conveyor.

Definition (simulator-free): ``config``, ``params`` (evidence card), ``protocol`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.models``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.
"""

TASK_ID = "CamshaftTending-v0"
