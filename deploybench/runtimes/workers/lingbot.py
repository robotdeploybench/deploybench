"""Run inside the upstream environment. No WebSocket server or training teachers needed."""

import json
import os
import signal
import sys
from contextlib import chdir
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory


def metadata(robot_config):
    return [
        "lingbotvla_cli.yaml",
        f"configs/robot_configs/{robot_config}.yaml",
        f"assets/norm_stats/{robot_config}.json",
    ]


def prepare(directory, source):
    from huggingface_hub import snapshot_download

    def fetch(key, revision, patterns):
        return Path(snapshot_download(source[key], revision=source[revision], allow_patterns=patterns)).resolve()

    files = metadata(source["robot_config"])
    adapter = fetch("adapter", "adapter_revision", files)
    processor = fetch("processor", "processor_revision", ["*.json", "*.txt", "*.jinja"])
    weights = fetch("checkpoint", "revision", ["*.safetensors", "model.safetensors.index.json"])
    # The base release has flat shards. Upstream looks three levels above hf_ckpt
    # for its YAML and resolves robot files relative to the working directory.
    for filename in files:
        target = directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((adapter / filename).resolve(strict=True))
    model = directory / "checkpoints/base/hf_ckpt"
    model.mkdir(parents=True)
    index = json.loads((weights / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Invalid LingBot shard name")
        (model / shard).symlink_to((weights / shard).resolve(strict=True))
    return model, processor, weights.name


def serve(channel, root, source):
    sys.path.insert(0, root)
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server, set_seed_everywhere

    with TemporaryDirectory() as directory:
        model, processor, revision = prepare(Path(directory), source)
        os.environ["QWEN3VL_PATH"] = str(processor)
        with chdir(directory):
            policy = LingbotVLAv2Server(str(model), use_length=30, chunk_ret=True)
            policy.vla.model.config.num_steps = source["num_steps"]
            channel.send(revision)
            while True:
                try:
                    request = channel.recv()
                except EOFError:
                    return
                if isinstance(request, int):
                    set_seed_everywhere(request)
                    policy.reset(source["robot_config"])
                    channel.send("ready")
                else:
                    channel.send(policy.infer(request)["action"])


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, sys.argv[2], json.loads(sys.argv[3]))
