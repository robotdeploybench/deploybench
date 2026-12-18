"""Executed by OpenPI's Python so its JAX, NumPy and MuJoCo pins stay isolated."""

import signal
import sys
from multiprocessing.connection import Connection

import jax
from openpi.policies.policy_config import create_trained_policy
from openpi.shared import download
from openpi.training.config import get_config


def serve(channel, checkpoint, config_name):
    jax.devices("gpu")
    config = get_config(config_name)
    # Cache separately because OpenPI training can leave a params-only directory.
    params = download.maybe_download(f"{checkpoint}/params", token="anon")
    download.maybe_download(f"{checkpoint}/assets/{config.data.assets.asset_id}", token="anon")
    policy = create_trained_policy(config, params.parent)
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
