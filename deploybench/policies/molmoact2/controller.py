"""Replan from current RGB and joint measurements at chunk boundaries."""

from deploybench.policies.yam import YamController

from . import CHECKPOINT, NORM_TAG, REVISION


class MolmoController(YamController):
    name = "molmoact2-yam"
    version = REVISION
    weights = CHECKPOINT
    action_hz = 30

    def __init__(self, model, prompt, horizon, preview=None):
        super().__init__(model, prompt, horizon, preview)
        self.config.update(norm_tag=NORM_TAG)


unpack_actions = MolmoController.unpack_actions
