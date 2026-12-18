"""Use OpenPI's 50 Hz bimanual ALOHA interface on simulated YAM."""

from deploybench.policies.yam import YamController

from . import CHECKPOINT, CONFIG


class Pi05Controller(YamController):
    name = "pi05-yam"
    version = "pi05_base"
    weights = CHECKPOINT
    action_hz = 50
    optional_wrists = True

    def __init__(self, model, prompt, horizon, preview=None):
        super().__init__(model, prompt, horizon, preview)
        self.config.update(openpi_config=CONFIG, norm_tag="trossen")
