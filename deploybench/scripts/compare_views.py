"""Side-by-side comparison of plant-video frames and simulated camera views (visual validation).

The plant videos are the user's private recordings: pass their paths on the command line; frames
are extracted with ffmpeg into runs/artichoke/reference_frames/ (gitignored) and nothing from the
videos is copied into the repository.

Usage (from the project root, after the simulated camera views are written to --sim-dir):
  python -m deploybench.scripts.compare_views --video2 /path/to/plant_video.mp4 \
      [--sim-dir runs/artichoke/snapshots] [--out runs/artichoke/compare.png]
Pairs (video time in s -> simulated camera): close-up 16.2 -> video1, wide 1.4 -> video2_wide.
The simulation models the machine and the robot only (D-031): compare the machine, not the plant. A second clip is a crop of the same recording (t2 = t1 + 10.58 s).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJ = Path.cwd()  # run from the repository root; outputs go to ./runs (gitignored)
PAIRS = (
    ("close-up (loading)", 16.2, "video1"),
    ("operator from behind", 1.4, "video2_wide"),
)


def extract(video: Path, t: float, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", str(out)], check=True
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video2", type=Path, required=True, help="the 28 s plant video (kept local, never committed)")
    ap.add_argument("--sim-dir", type=Path, default=PROJ / "runs" / "artichoke" / "snapshots")
    ap.add_argument("--out", type=Path, default=PROJ / "runs" / "artichoke" / "compare.png")
    ap.add_argument("--height", type=int, default=560)
    args = ap.parse_args()
    ref_dir = PROJ / "runs" / "artichoke" / "reference_frames"
    cols = []
    for label, t, cam in PAIRS:
        real = Image.open(extract(args.video2, t, ref_dir / f"v2_t{t:05.1f}.png")).convert("RGB")
        sim = Image.open(args.sim_dir / f"{cam}.png").convert("RGB")
        pair = []
        for im, tag in ((real, f"plant video t={t:.1f}s"), (sim, f"simulation: {cam}")):
            w = int(im.width * args.height / im.height)
            im = im.resize((w, args.height))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, w, 18], fill=(0, 0, 0))
            d.text((4, 3), f"{label} | {tag}", fill=(255, 255, 0))
            pair.append(np.asarray(im))
        cols.append(np.concatenate(pair, axis=1))
        cols.append(np.full((args.height, 8, 3), 255, np.uint8))
    sheet = np.concatenate(cols[:-1], axis=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
