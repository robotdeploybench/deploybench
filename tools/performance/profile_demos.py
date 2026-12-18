"""Time online collection, including the real LeRobot encoder and verification."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from deploybench.demonstrations import TASKS
from deploybench.demonstrations.verify import verify
from deploybench.scripts import demos


def profile(task, out, seconds):
    if (out / task).exists() or (out / f".{task}.inprogress").exists():
        raise FileExistsError(out / task)
    parser = argparse.ArgumentParser()
    demos.add_arguments(parser)
    args = parser.parse_args(["collect", task, "--seeds", "100:102", "--out", str(out)])
    args.timeout = args.seconds = seconds
    totals = Counter()

    def measure(name, function):
        def call(*a, **kw):
            start = perf_counter()
            result = function(*a, **kw)
            totals[name] += perf_counter() - start
            return result

        return call

    station = demos.station

    def instrument(*a, **kw):
        env, make = station(*a, **kw)
        for obj, attr, key in [(env.sim, "step", "physics"), (env.ik, "solve", "ik"), (env, "render", "rgb")]:
            stack.enter_context(patch.object(obj, attr, measure(key, getattr(obj, attr))))

        def expert():
            controller = make()
            for attr in ["reset", "act"]:
                stack.enter_context(patch.object(controller, attr, measure("expert", getattr(controller, attr))))
            return controller

        return env, expert

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with ExitStack() as stack:
        stack.enter_context(patch.object(demos, "station", instrument))
        for attr in ["add_frame", "save_episode", "finalize"]:
            stack.enter_context(
                patch.object(LeRobotDataset, attr, measure("encode_write", getattr(LeRobotDataset, attr)))
            )
        stack.enter_context(patch.object(demos, "assemble", measure("assembly", demos.assemble)))
        measure("collection", demos.run)(args)
    measure("verify", verify)(out / task)
    totals["frames"] = json.loads((out / task / "summary.json").read_text())["frames"]
    print(task, totals, flush=True)
    (out / f"{task}.json").write_text(json.dumps(totals, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    options = parser.parse_args()
    for task in TASKS:
        profile(task, options.out, options.seconds)
