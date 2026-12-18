"""Replan from current RGB and joint measurements at chunk boundaries."""

from deploybench.embodiments.yam import YamControl
from deploybench.policies import CHECKPOINTS
from deploybench.policies.chunked import ChunkedController

from . import CHECKPOINT, NORM_TAG, REVISION


class MolmoController(ChunkedController):
    control = YamControl
    name = "molmoact2-yam"
    version = REVISION
    weights = CHECKPOINT
    action_hz = 30

    def __init__(self, model, prompt, horizon, preview=None):
        super().__init__(model, prompt, horizon, preview)
        self.config.update(num_steps=CHECKPOINTS["molmoact2"]["num_steps"], norm_tag=NORM_TAG)


unpack_actions = MolmoController.unpack_actions
