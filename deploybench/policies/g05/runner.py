"""Run Galaxea's continuous YAM policy through its reference adapter."""

from pathlib import Path

from deploybench.embodiments.yam import YamControl
from deploybench.policies import CHECKPOINTS
from deploybench.policies.chunked import ChunkedController
from deploybench.policies.open_track.local import auxiliary, local_client, runtime_root
from deploybench.policies.open_track.setup import install
from deploybench.policies.open_track.snapshots import storage
from deploybench.policies.session import run_episodes

SPEC = CHECKPOINTS["g05"]


class G05Controller(ChunkedController):
    control = YamControl
    name = "g05-yam"
    weights = SPEC["checkpoint"]
    action_hz = 30
    image_size = (224, 224)

    def __init__(self, client, episode, revision, preview):
        self.version = revision
        super().__init__(client, episode.prompt, episode.horizon, preview)
        self.config["num_steps"] = SPEC["num_steps"]


def run_g05(args):
    from huggingface_hub import snapshot_download

    install("g05", runtime_root())
    auxiliary("g05", download=True)
    directory = Path(snapshot_download(SPEC["checkpoint"], revision=SPEC["revision"], cache_dir=storage() / "g05"))
    with local_client("g0.5", directory=directory, device=args.device, num_steps=SPEC["num_steps"]) as client:

        def create_controller(episode, stack, preview):
            client.reset(episode.seed)
            return G05Controller(client, episode, directory.name, preview)

        run_episodes(args, create_controller)
