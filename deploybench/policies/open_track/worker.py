"""Private pipe entry point. Only import model libraries in their own Python environment."""

import random
import sys
from multiprocessing.connection import Connection
from pathlib import Path


def load(key, root, checkpoint, processor, *extra):
    if key == "pi05":
        from colosseum_policy_server.yam_pi05 import Pi05YAMRuntime

        return Pi05YAMRuntime(checkpoint, processor, num_steps=10)
    if key == "groot":
        from colosseum_policy_server.yam_groot import GrootYAMRuntime

        return GrootYAMRuntime(checkpoint, base_model=extra[0], processor=processor)
    if key == "lingbot":
        from colosseum_policy_server.yam_lingbot import LingBotYAMRuntime

        weights = checkpoint / "checkpoints/global_step_40000/hf_ckpt"
        return LingBotYAMRuntime(weights, source_root=root / "lingbot-vla-v2", processor=processor)
    if key == "g05":
        from colosseum_policy_server.yam_g05 import G05YAMRuntime

        source = root / "GalaxeaVLA"
        sys.path.insert(0, str(source / "src"))
        return G05YAMRuntime(checkpoint, source_root=source, processor=processor)
    raise ValueError(key)


def main():
    import numpy as np
    import torch

    with Connection(int(sys.argv[1])) as channel:
        model = load(sys.argv[2], *map(Path, sys.argv[4:]))
        if sys.argv[2] == "g05":
            model.inferencer.policy.model.fm_helper.num_inference_steps = int(sys.argv[3])
        channel.send("ready")
        while True:
            try:
                command, value = channel.recv()
            except EOFError:
                return
            if command == "reset":
                random.seed(value)
                np.random.seed(value)
                torch.manual_seed(value)
                channel.send("reset")
            elif command == "act":
                channel.send(model.infer(value)["actions"])
            else:
                raise ValueError(command)


if __name__ == "__main__":
    sys.stdout = sys.stderr
    main()
