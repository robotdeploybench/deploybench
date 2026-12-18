"""Use OpenPI's 50 Hz bimanual ALOHA interface on simulated YAM."""

from deploybench.embodiments.yam import YamControl
from deploybench.policies import CHECKPOINTS
from deploybench.policies.chunked import ChunkedController

from . import CHECKPOINT, CONFIG, REVISION


class Pi05Controller(ChunkedController):
    control = YamControl
    name = "pi05-yam"
    version = "pi05_base"
    weights = CHECKPOINT
    action_hz = 50
    optional_wrists = True

    def __init__(self, model, prompt, horizon, preview=None):
        super().__init__(model, prompt, horizon, preview)
        self.config.update(
            num_steps=CHECKPOINTS["pi05"]["num_steps"], revision=REVISION, openpi_config=CONFIG, norm_tag="trossen"
        )
