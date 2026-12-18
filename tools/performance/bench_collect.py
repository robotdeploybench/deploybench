"""Time fresh CLI collection plus decode verification on exactly matched seeds."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import psutil
import pyarrow.parquet as pq

from deploybench.demonstrations import TASKS


def run(args, log):
    peak = vram = 0
    start = time.perf_counter()
    with subprocess.Popen([sys.executable, "-m", "deploybench.cli", "demos", *args], stdout=log, stderr=log) as proc:
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [root, *root.children(recursive=True)]))
            except psutil.NoSuchProcess:
                pass
            used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            vram = max(vram, sum(map(int, used.split())))
            time.sleep(0.25)
        if proc.returncode:
            raise RuntimeError(f"See {log.name}")
    return time.perf_counter() - start, peak, vram


def compare(left, right):
    if (left / "episodes.jsonl").read_bytes() != (right / "episodes.jsonl").read_bytes():
        raise ValueError(f"Episode mismatch for {right}")
    for path in sorted((left / "privileged").glob("*.npz")):
        with np.load(path) as a, np.load(right / path.relative_to(left)) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    for path in (left / "lerobot/data").rglob("*.parquet"):
        assert pq.read_table(path).equals(pq.read_table(right / path.relative_to(left)))
    errors = []
    for path in sorted((left / "lerobot/videos").rglob("*.mp4")):
        with av.open(str(path)) as a, av.open(str(right / path.relative_to(left))) as b:
            for x, y in zip(a.decode(video=0), b.decode(video=0), strict=True):
                errors.append(
                    np.abs(x.to_ndarray(format="rgb24").astype(np.int16) - y.to_ndarray(format="rgb24")).mean()
                )
    return float(np.mean(errors))


def benchmark(args):
    for task in args.tasks:
        for name in args.modes:
            out = args.out / name
            out.mkdir(parents=True, exist_ok=True)
            if (out / task).exists() or (out / f".{task}.inprogress").exists():
                raise FileExistsError(out / task)
            opts = ["--out", str(out)]
            length = str(args.seconds)
            flags = [] if name == "online" else ["--workers", str(args.workers), "--renderer", name, "--devices", "0"]
            if name == "mjwarp":
                flags.extend(["--batch-size", str(args.batch)])
            with (out / f"{task}.log").open("w") as log:
                wall, rss, gpu = run(
                    ["collect", task, "--seeds", args.seeds, "--timeout", length, "--seconds", length, *opts, *flags],
                    log,
                )
                audit, _, _ = run(["verify", task, *opts], log)
            summary = json.loads((out / task / "summary.json").read_text())
            error = compare(args.out / "online" / task, out / task) if name != "online" else 0
            size = sum(p.stat().st_size for p in (out / task).rglob("*") if p.is_file())
            row = dict(
                task=task,
                mode=name,
                frames=summary["frames"],
                collection=wall,
                verify=audit,
                verified_x=summary["hours"] * 3600 / (wall + audit),
                peak_rss=rss,
                device_mib=gpu,
                bytes=size,
                mae=error,
            )
            print(row, flush=True)
            with (args.out / "results.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--seeds", default="100:102")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument(
        "--modes", nargs="+", choices=["online", "mujoco", "mjwarp"], default=["online", "mujoco", "mjwarp"]
    )
    benchmark(parser.parse_args())
