"""``ArtichokeLoading-v0``: robot loading of a hand-fed rotary artichoke peeler (one machine).

Definition (simulator-free): ``config``, ``params`` (evidence card), ``protocol`` (frozen
evaluation protocol), ``metrics`` (summary from the event log). Reusable models and their
versioned assets live in ``deploybench.models``. The simulator implementation runs on the backend
layer (``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.
"""

TASK_ID = "ArtichokeLoading-v0"
