"""Load the base policy once per batch."""

from deploybench.policies.session import run_episodes

from .controller import Pi05Controller
from .model import load_model


def run_pi05(args):
    with load_model(args.openpi_python, args.device) as model:

        def create_controller(episode, stack, preview):
            model.reset(episode.seed)
            return Pi05Controller(model, episode.prompt, episode.horizon, preview)

        run_episodes(args, create_controller)
