"""``BoxFolding-v0``: Autonomous folding of a flat die-cut cardboard box by an ALOHA-style bimanual robot (two ViperX 300 6DOF arms), reference video datasets/aloha_box_folding/reference.mp4

Definition (simulator-free): ``config``, ``params`` (evidence card), ``protocol`` (frozen evaluation protocol),
``metrics`` (summary from the event log), ``envspec`` (observation, action, reward). Reusable models and their
versioned assets live in ``deploybench.models``. The simulator implementation runs on the backend layer
(``deploybench.sim``, MuJoCo) with robots from MuJoCo Menagerie.

Scaffolded by ``python -m deploybench.scripts.new_task``: every ``TODO`` marks something to replace with the real
operation (``docs/guide/development.md#add-a-task``).
"""

TASK_ID = "BoxFolding-v0"
