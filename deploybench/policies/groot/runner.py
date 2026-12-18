"""Keep one GR00T instance alive across episodes."""

from contextlib import contextmanager
from pathlib import Path

from deploybench.policies import CHECKPOINTS
from deploybench.policies.local_worker import worker_channel
from deploybench.policies.runtime import ensure_runtime
from deploybench.policies.session import run_episodes

from . import CHECKPOINT, EMBODIMENT_TAG, REVISION
from .controller import GrootController


class GrootModel:
    def __init__(self, channel, checkpoint):
        self.channel = channel
        self.checkpoint = checkpoint
        self.revision = channel.recv()

    def reset(self, seed):
        self.seed = seed

    def predict(self, observation):
        self.channel.send((self.seed, observation))
        self.seed = None
        return self.channel.recv()


@contextmanager
def load_model(python, device, checkpoint, revision=None, offline=False):
    if revision is None:
        revision = REVISION if checkpoint == CHECKPOINT else ""
    # Use Isaac's cache support and skip the tokenizer's unrelated Hub lookup.
    env = {"GROOT_PATCH_MISTRAL": "1", "GROOT_HF_LOCAL_FIRST": "1", "NO_ALBUMENTATIONS_UPDATE": "1"}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    if python == "auto":
        existing = Path("../frameworks/Isaac-GR00T/.venv/bin/python")
        python = existing if existing.is_file() else ensure_runtime("groot", offline)[0]
    with worker_channel(
        python,
        device,
        Path(__file__).with_name("worker.py"),
        checkpoint,
        revision,
        EMBODIMENT_TAG,
        str(CHECKPOINTS["groot"]["num_steps"]),
        name="GR00T",
        flag="--groot-python",
        extra_env=env,
    ) as channel:
        yield GrootModel(channel, checkpoint)


def run_groot(args):
    with load_model(args.groot_python, args.device, args.checkpoint, args.revision, args.offline) as model:

        def create_controller(episode, stack, preview):
            model.reset(episode.seed)
            return GrootController(model, episode.prompt, episode.horizon, preview)

        run_episodes(args, create_controller)
