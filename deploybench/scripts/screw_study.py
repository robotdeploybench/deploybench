"""Measure the human sorting cycle from the hand-tracking data of the source dataset (numbers only).

    uv run --extra datasets python -m deploybench.scripts.screw_study [--root datasets/aprilrobotics_sample]

Reads ``observation.state`` (head pose 7, wrist pose 7, 21 hand keypoints x 3, at 30 fps) of episodes
0-2 ("Sort the screws") of ``aprilrobotics/sample`` (CC-BY-4.0, revision
73574b7088753572a29a7886efd603299daa209a), downloaded into the git-ignored ``datasets/`` folder, and
prints the quantities of ``deploybench.tasks.screw_sorting.params``: the wrist's excursions over the
bin (a placement each), the interval between them, the dwell, the compartment pitch and the box
position. No video frame is read, nothing is written to the repository.

Needs ``pyarrow`` and ``pandas`` (the optional ``datasets`` extra; never core dependencies).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FPS = 30.0
EPISODES = (0, 1, 2)
BIN_SIDE_Y = -0.08  # m: the wrist is "over the bin" once it is this far past the box side (world y)
MIN_VISIT_S = 0.1


def _smooth(a: np.ndarray, k: int = 7) -> np.ndarray:
    pad = np.pad(a, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode="valid") for i in range(a.shape[1])], axis=1)


def _visits(y: np.ndarray) -> list[tuple[int, int]]:
    inside = y > BIN_SIDE_Y
    out, i = [], 0
    while i < len(y):
        if inside[i]:
            j = i
            while j < len(y) and inside[j]:
                j += 1
            if (j - i) / FPS >= MIN_VISIT_S:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def study(root: Path) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as err:  # pragma: no cover - depends on the optional extra
        raise SystemExit('this script needs pyarrow and pandas: pip install "deploybench[datasets]"') from err
    frame = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pandas()
    state = np.stack(frame["observation.state"].values)
    episode = frame["episode_index"].values
    out: dict = {}
    intervals, dwell, xs, knuckle, box_wrist = [], [], [], [], []
    for e in EPISODES:
        s = state[episode == e]
        wrist = _smooth(s[:, 7:10])
        keypoints = s[:, 14:].reshape(-1, 21, 3)
        knuckle.append(np.linalg.norm(keypoints[:, 5] - keypoints[:, 17], axis=1).mean())
        y = wrist[:, 1]
        visits = _visits(y)
        starts = np.array([a for a, _ in visits]) / FPS
        gaps = np.diff(starts)
        intervals += list(gaps)
        dwell += [(b - a) / FPS for a, b in visits]
        xs += [float(wrist[a + int(np.argmax(y[a:b])), 0]) for a, b in visits]
        for (_, b), (a2, _) in zip(visits[:-1], visits[1:], strict=True):
            box_wrist.append(wrist[b + int(np.argmin(y[b:a2])), :3])
        out[f"episode{e}"] = {
            "duration_s": len(s) / FPS,
            "placements": len(visits),
            "mean_interval_s": float(gaps.mean()),
            "rate_per_min": float(60.0 / gaps.mean()),
        }
    gaps = np.array(intervals)
    centres = np.array([0.87, 0.97, 1.07])  # k-means (1-D, 3 clusters) of the dwell x
    for _ in range(30):
        label = np.argmin(np.abs(np.array(xs)[:, None] - centres[None]), axis=1)
        centres = np.array([np.array(xs)[label == k].mean() for k in range(3)])
    box = np.array(box_wrist)
    out["pooled"] = {
        "placements": len(xs),
        "mean_interval_s": float(gaps.mean()),
        "median_interval_s": float(np.median(gaps)),
        "p10_p90_interval_s": [float(np.percentile(gaps, 10)), float(np.percentile(gaps, 90))],
        "rate_per_min": float(60.0 / gaps.mean()),
        "dwell_mean_s": float(np.mean(dwell)),
        "compartment_x_centres_m": centres.round(3).tolist(),
        "compartment_pitch_m": float(np.diff(centres).mean()),
        "placements_per_compartment": [int((label == k).sum()) for k in range(3)],
        "knuckle_width_m": float(np.mean(knuckle)),
        "box_wrist_mean_xyz_m": box.mean(0).round(3).tolist(),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("datasets/aprilrobotics_sample"))
    args = parser.parse_args(argv)
    print(json.dumps(study(args.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
