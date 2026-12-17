"""Share one local model across independent simulation episodes."""

from deploybench.policies.session import run_episodes

from . import CHECKPOINT, REVISION
from .controller import MolmoController
from .model import MolmoModel


def run_molmoact2(args):
    model = MolmoModel(CHECKPOINT, REVISION, args.device, args.seed)

    def create_controller(episode, stack, preview):
        model.generator.manual_seed(episode.seed)
        return MolmoController(model, episode.prompt, episode.horizon, preview)

    run_episodes(args, create_controller)
