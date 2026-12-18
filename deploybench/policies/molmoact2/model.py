"""Keep checkpoint-specific Transformers code out of the simulation loop."""

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from deploybench.policies import CHECKPOINTS

from . import NORM_TAG


class MolmoModel:
    def __init__(self, checkpoint, revision, device, seed, *, directory=None):
        if not torch.cuda.is_available():
            raise RuntimeError("MolmoAct2 requires a CUDA GPU")
        self.generator = torch.Generator(device=device).manual_seed(seed)
        # predict_action looks up norm_stats.json relative to the local model directory.
        directory = directory or snapshot_download(checkpoint, revision=revision)
        self.processor = AutoProcessor.from_pretrained(directory, trust_remote_code=True, extra_special_tokens={})
        self.model = AutoModelForImageTextToText.from_pretrained(
            directory, trust_remote_code=True, dtype=torch.float32, device_map={"": device}
        ).eval()

    @torch.inference_mode()
    def predict(self, images, state, prompt, *, num_steps=None):
        result = self.model.predict_action(
            processor=self.processor,
            images=[Image.fromarray(images[f"video.{role}"]) for role in ("overhead", "wrist_l", "wrist_r")],
            task=prompt,
            state=state,
            norm_tag=NORM_TAG,
            inference_action_mode="continuous",
            num_steps=CHECKPOINTS["molmoact2"]["num_steps"] if num_steps is None else num_steps,
            enable_cuda_graph=False,
            generator=self.generator,
        )
        return result.actions.squeeze(0).cpu().numpy()
