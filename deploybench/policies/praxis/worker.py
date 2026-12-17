"""Run under the isolated Praxis interpreter. Only inference resolves weights."""

import os
import signal
import sys
import tomllib
from multiprocessing.connection import Connection
from pathlib import Path


def load_pipeline(checkpoint, revision):
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (11, 0), (12, 0)}:
        raise RuntimeError("Praxis NVFP4 requires CUDA SM100, SM103, SM110 or SM120")

    from praxis.model import SamplerSettings
    from praxis.pipeline import PraxisPipeline

    path = snapshot_download(checkpoint, revision=revision)
    with (Path(__file__).parents[1] / "checkpoints.toml").open("rb") as file:
        sources = tomllib.load(file)["praxis"]
    wan, qwen = sources["vae"], sources["text_encoder"]
    vae = hf_hub_download(wan["checkpoint"], wan["filename"], revision=wan["revision"])
    text = snapshot_download(qwen["checkpoint"], revision=qwen["revision"])
    return PraxisPipeline(
        checkpoint=path,
        vae_weights=vae,
        text_encoder=text,
        device="cuda",
        sampler=SamplerSettings(num_steps=2, cfg_scale=1.0, cfg_video_scale=1.0, t_shift=1.0),
        routed_precision="nvfp4",
        nvfp4_cache=os.getenv("PRAXIS_NVFP4_CACHE"),
    )


def serve(channel, checkpoint, revision):
    pipe = load_pipeline(checkpoint, revision)
    from praxis.bimanual import wire_to_arrays

    channel.send("ready")
    while True:
        try:
            inputs, prompt, seed = channel.recv()
        except EOFError:
            return
        session = pipe.session(prompt=prompt, seed=seed, max_context_chunks=0, skip_last_video=True)
        channel.send(wire_to_arrays(session.step(inputs).commands))


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, *sys.argv[2:])
