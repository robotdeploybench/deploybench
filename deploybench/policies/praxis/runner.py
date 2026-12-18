"""Load one Praxis pipeline for all episodes of a local session."""

import os
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

from deploybench.core.paths import cache_dir
from deploybench.policies.local_worker import worker_channel
from deploybench.policies.runtime import ensure_runtime
from deploybench.policies.session import run_episodes

from . import CHECKPOINT, PYTHON
from .controller import PraxisController


class PraxisModel:
    def __init__(self, channel, timeout_s):
        self.channel = channel
        self.timeout_s = timeout_s

    def predict(self, inputs, prompt, seed):
        self.channel.send((inputs, prompt, seed))
        if self.timeout_s is not None and not self.channel.poll(self.timeout_s):
            raise RuntimeError("Praxis inference timed out")
        return self.channel.recv()


@contextmanager
def load_model(python, device, revision, offline=False, timeout_s=None):
    if python == "auto":
        if os.access(PYTHON, os.X_OK):
            python = PYTHON
        else:
            # Avoid installing the CUDA 13 stack on a host without a compatible GPU.
            if shutil.which("nvidia-smi"):
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and not {"10.0", "10.3", "11.0", "12.0"}.intersection(result.stdout.split()):
                    raise RuntimeError("Praxis NVFP4 requires CUDA SM100, SM103, SM110 or SM120")
            python, _ = ensure_runtime("praxis", offline)
    cache = os.environ.get("PRAXIS_NVFP4_CACHE")
    env = {"PRAXIS_NVFP4_CACHE": cache if cache is not None else str(cache_dir("praxis", "nvfp4").resolve())}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    with worker_channel(
        python,
        device,
        Path(__file__).with_name("worker.py"),
        CHECKPOINT,
        revision,
        name="Praxis",
        flag="--praxis-python or PRAXIS_PYTHON",
        extra_env=env,
    ) as channel:
        if channel.recv() != "ready":
            raise RuntimeError("Praxis pipeline failed to initialize")

        yield PraxisModel(channel, timeout_s)


def run_praxis(args):
    with load_model(args.praxis_python, args.device, args.revision, args.offline) as model:

        def create_controller(episode, stack, preview):
            return PraxisController(
                model.predict, episode.prompt, episode.horizon, episode.seed, episode.revision, preview
            )

        run_episodes(args, create_controller)
