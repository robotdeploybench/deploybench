"""Hand statistics of Egocentric-10K episodes, from the dataset's own labels (no video is read).

Reproduces the numbers behind ``BoxPacking-v0``'s human reference (``tasks/box_packing/params.py``):
duration, hand presence, hand scale, the distance between the wrists and the intervals between
grasp onsets (thumb-index pinch distance with hysteresis). The labels are automatic (hand pose by
MediaPipe, depth from an assumed average hand size), so every number is an estimate.

    uv run --with pyarrow --with numpy python -m deploybench.scripts.egocentric_hands --episodes 160 163 164

pyarrow is not a dependency of DeployBench; the dataset is read from the git-ignored ``datasets/``
folder (revision in ``datasets/arete_egocentric_sample/REVISION``). Nothing from it is copied into the
repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("datasets/arete_egocentric_sample")
CLOSE, OPEN = 0.030, 0.050  # m, pinch distance thresholds of the grasp onset (hysteresis)
FPS = 15.0


def grasp_onsets(pinch: np.ndarray, valid: np.ndarray) -> list[float]:
    """Times (s) at which the pinch distance drops below ``CLOSE`` after having been above ``OPEN``."""
    smooth = np.convolve(pinch, np.ones(3) / 3, mode="same")
    closed, onsets = False, []
    for i in range(len(smooth)):
        if not valid[i]:
            continue
        if not closed and smooth[i] < CLOSE:
            closed = True
            onsets.append(i / FPS)
        elif closed and smooth[i] > OPEN:
            closed = False
    return onsets


def merge(times: list[float], gap: float = 0.6) -> list[float]:
    """Onsets of the two hands closer than ``gap`` s belong to the same box."""
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > gap:
            out.append(t)
    return out


def episode_stats(table, episode: int) -> dict:
    mask = np.asarray(table["episode_index"]) == episode
    ee = np.stack(table["observation.hands.ee"].to_numpy(zero_copy_only=False)[mask])
    valid = np.stack(table["observation.hands.valid"].to_numpy(zero_copy_only=False)[mask]) > 0
    kp3d = np.stack(table["observation.hands.kp3d"].to_numpy(zero_copy_only=False)[mask]).reshape(-1, 2, 21, 3)
    both = valid[:, 0] & valid[:, 1]
    wrist_gap = np.linalg.norm(kp3d[:, 0, 0] - kp3d[:, 1, 0], axis=-1)[both]
    scale = np.linalg.norm(kp3d[:, :, 9] - kp3d[:, :, 0], axis=-1)[valid]
    onsets = []
    for hand in (0, 1):
        pinch = ee[:, 10 * hand + 9]
        onsets += grasp_onsets(pinch, valid[:, hand])
    merged = merge(onsets)
    gaps = np.diff(merged)
    return {
        "episode": episode,
        "frames": int(mask.sum()),
        "duration_s": round(float(mask.sum()) / FPS, 2),
        "hand_presence": {"left": round(float(valid[:, 0].mean()), 3), "right": round(float(valid[:, 1].mean()), 3)},
        "hand_scale_wrist_to_middle_knuckle_m_median": round(float(np.median(scale)), 3),
        "inter_wrist_m_p5_p50_p95": [round(float(v), 3) for v in np.percentile(wrist_gap, [5, 50, 95])],
        "grasp_onsets_merged": len(merged),
        "grasp_interval_s_median": round(float(np.median(gaps)), 2) if len(gaps) else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="local copy of the dataset")
    parser.add_argument("--episodes", type=int, nargs="+", default=[164])
    args = parser.parse_args(argv)
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit(
            "needs pyarrow: uv run --with pyarrow --with numpy python -m deploybench.scripts.egocentric_hands"
        ) from None
    table = pq.read_table(args.root / "data/chunk-000/file-000.parquet")
    revision = (args.root / "REVISION").read_text().strip() if (args.root / "REVISION").exists() else "unknown"
    print(json.dumps({"revision": revision, "episodes": [episode_stats(table, e) for e in args.episodes]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
