"""Offline Open Track clients. Keep incompatible model stacks outside the simulator."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import InvalidCommand
from .local_worker import worker_channel
from .yam_setup import ENVIRONMENTS, check_source
from .yam_snapshots import SNAPSHOTS, snapshot, storage, verify

AUX = json.loads(Path(__file__).with_name("yam_aux.json").read_text())
# Registry name -> snapshot, native targets per decision, saved preprocessing.
LOCAL = {
    "pi0.5": ("pi05", 30, "lerobot-pi05-quantiles"),
    "gr00t-n1.7": ("groot", 16, "lerobot-new_embodiment"),
    "lingbot-vla-v2-6b": ("lingbot", 30, "molmoact2_yam_abs"),
    "g0.5": ("g05", 32, "yam-relative-arms"),
}


def runtime_root():
    return Path(os.getenv("DEPLOYBENCH_YAM_ENV", "~/.cache/deploybench/yam")).expanduser().resolve()


def auxiliary(key, *, download=False, audit=True):
    assets = {}
    for name in [key, "base"] if key == "groot" else [key]:
        spec = AUX[name]
        repo, rev = spec["checkpoint"], spec["revision"]
        cache = storage() / "aux"
        if download:
            from huggingface_hub import snapshot_download

            snapshot_download(repo, revision=rev, cache_dir=cache, allow_patterns=list(spec["files"]))
        path = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        if audit:
            verify(path, spec["files"])
        assets[name] = path.resolve()
    return assets


def interpreter(key):
    folder = runtime_root() / ENVIRONMENTS[key] / "bin"
    return folder / "worker" if (folder / "worker").is_file() else folder / "python"


class Client:
    def __init__(self, name, channel):
        self.key, self.steps, _ = LOCAL[name]
        self.channel = channel

    def receive(self, timeout):
        if not self.channel.poll(timeout):
            raise TimeoutError(f"{self.key} worker timeout")
        return self.channel.recv()

    def reset(self, seed):
        self.channel.send(("reset", seed))
        if self.receive(30) != "reset":
            raise RuntimeError("YAM worker did not reset")

    def __call__(self, url, payload, timeout):
        self.channel.send(("act", payload))
        actions = np.asarray(self.receive(timeout), dtype=np.float32)
        if actions.shape != (self.steps, 14) or not np.isfinite(actions).all():
            raise InvalidCommand(f"expected {self.steps} finite absolute YAM commands")
        actions[:, 6::7] = actions[:, 6::7].clip(0, 1)
        spec = SNAPSHOTS[self.key]
        return dict(actions=actions, control_hz=30, model=spec["checkpoint"], revision=spec["revision"])


@contextmanager
def local_client(name):
    if name == "molmoact2":
        from .molmoact2.local import LocalMolmo

        yield LocalMolmo()
        return
    key = LOCAL[name][0]
    check_source(key, runtime_root())
    directory = snapshot(key).resolve()
    assets = auxiliary(key)
    with worker_channel(
        interpreter(key),
        "cuda:0",
        Path(__file__).with_name("yam_worker.py"),
        key,
        runtime_root(),
        directory,
        *assets.values(),
        name=key,
        flag="DEPLOYBENCH_YAM_ENV",
        extra_env={"HF_HUB_OFFLINE": "1", "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
    ) as channel:
        client = Client(name, channel)
        if client.receive(900) != "ready":
            raise RuntimeError(f"{key} worker did not initialize")
        yield client
