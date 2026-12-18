"""Executed by OpenPI's Python so its JAX, NumPy and MuJoCo pins stay isolated."""

import signal
import sys
from multiprocessing.connection import Connection

import jax
from huggingface_hub import snapshot_download
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config


def serve(channel, checkpoint, config_name, revision, num_steps):
    jax.devices("gpu")
    config = get_config(config_name)
    directory = snapshot_download(
        checkpoint, revision=revision, allow_patterns=["params/*", f"assets/{config.data.assets.asset_id}/*"]
    )
    policy = create_trained_policy(config, directory, sample_kwargs={"num_steps": int(num_steps)})
    channel.send((config.model.action_horizon, config.model.action_dim))
    while True:
        try:
            observation, noise = channel.recv()
        except EOFError:
            return
        channel.send(policy.infer(observation, noise=noise)["actions"])


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, *sys.argv[2:])
