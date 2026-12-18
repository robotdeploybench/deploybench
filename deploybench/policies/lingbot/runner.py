"""Run the upstream LingBot policy in its own Python environment."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from deploybench.embodiments.yam import YamControl
from deploybench.policies import CHECKPOINTS
from deploybench.policies.chunked import ChunkedController
from deploybench.policies.session import run_episodes
from deploybench.runtimes.channel import worker_channel, worker_script
from deploybench.runtimes.environments import ensure_runtime

from . import CHECKPOINT


class LingBotController(ChunkedController):
    control = YamControl
    name = "lingbot-vla-v2-6b-yam"
    action_hz = 30
    weights = CHECKPOINT

    def __init__(self, model, prompt, horizon, preview=None):
        self.version = model.revision
        super().__init__(model, prompt, horizon, preview)
        self.config.update({k: v for k, v in CHECKPOINTS["lingbot"].items() if k.startswith(("adapter", "processor"))})
        self.config["num_steps"] = CHECKPOINTS["lingbot"]["num_steps"]
        self.config["robot_config"] = CHECKPOINTS["lingbot"]["robot_config"]


class LingBotModel:
    def __init__(self, channel):
        self.channel = channel
        self.revision = channel.recv()

    def reset(self, seed):
        self.channel.send(seed)
        if self.channel.recv() != "ready":
            raise RuntimeError("LingBot failed to reset")

    def predict(self, images, state, prompt):
        self.channel.send(
            {
                "task": prompt,
                "observation.state": state,
                "observation.images.top": images["video.overhead"],
                "observation.images.left": images["video.wrist_l"],
                "observation.images.right": images["video.wrist_r"],
            }
        )
        return self.channel.recv()


@contextmanager
def load_model(args):
    entrypoint = "deploy/lingbot_vla_v2_policy.py"
    root = Path(args.lingbot_root).resolve() if args.lingbot_root != "auto" else None
    legacy = Path("../frameworks/lingbot-vla-v2").resolve()
    if root is None and (legacy / entrypoint).is_file():
        root = legacy
    python = args.lingbot_python
    if root is not None:
        if not (root / entrypoint).is_file():
            raise RuntimeError(f"{root} is missing {entrypoint}")
        local_python = root / ".venv/bin/python"
        if python == "auto" and os.access(local_python, os.X_OK):
            python = str(local_python)
    if root is None or python == "auto":
        managed_python, root = ensure_runtime(
            "lingbot", args.offline, source_override=root, install_python=python == "auto"
        )
        if python == "auto":
            python = str(managed_python)
    with worker_channel(
        python,
        args.device,
        worker_script("lingbot"),
        str(root),
        json.dumps({**CHECKPOINTS["lingbot"], "revision": args.revision}),
        name="LingBot",
        flag="--lingbot-python or LINGBOT_PYTHON",
        extra_env={"HF_HUB_OFFLINE": "1"} if args.offline else None,
    ) as channel:
        yield LingBotModel(channel)


def run_lingbot(args):
    with load_model(args) as model:

        def create_controller(episode, stack, preview):
            model.reset(episode.seed)
            return LingBotController(model, episode.prompt, episode.horizon, preview)

        run_episodes(args, create_controller)
