"""Launched with the Isaac-GR00T interpreter, independent of DeployBench."""

import random
import signal
import sys
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


def configure_xdof(policy):
    processor = policy.processor
    tag = policy.embodiment_tag.value
    state_action = processor.state_action_processor
    params = state_action.norm_params[tag]["action"]
    # N1.7 has empty absolute wrist statistics. Isaac derives the channel
    # count from those arrays even when decoding relative XYZ + rotation 6D.
    # Recover the widths before building the action mask or slicing outputs.
    for side in ("left", "right"):
        wrist = params[f"{side}_wrist_eef"]
        if wrist["dim"].item() == 0 and wrist["min"].shape == (40, 9):
            wrist["dim"] = np.array(9)


def serve(channel, checkpoint, revision, embodiment_tag, num_steps):
    import torch
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from huggingface_hub import snapshot_download

    if not torch.cuda.is_available():
        raise RuntimeError("GR00T requires a visible CUDA GPU")
    if Path(checkpoint).is_dir():
        path = checkpoint
        revision = "local"
    else:
        path = snapshot_download(checkpoint, revision=revision or None, allow_patterns=["*.json", "*.safetensors"])
        revision = Path(path).name
    policy = Gr00tPolicy(embodiment_tag=embodiment_tag, model_path=path, device="cuda:0")
    policy.model.action_head.num_inference_timesteps = int(num_steps)
    configure_xdof(policy)
    channel.send(revision)
    while True:
        try:
            seed, observation = channel.recv()
        except EOFError:
            return
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            policy.reset()
        actions, _ = policy.get_action(observation)
        channel.send(actions)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, *sys.argv[2:])
