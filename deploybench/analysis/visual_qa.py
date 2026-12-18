"""Compare the five industrial cells at construction and after reset, without running a controller.

    MUJOCO_GL=egl python -m deploybench.analysis.visual_qa --out runs/visual-qa --seed 0

See docs/validation/demos.md for framing, measurements and limitations.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from deploybench.registry import build

# World-space targets (m). Only translation changes between the diagnostic views.
TARGETS = {
    "ArtichokeLoading-v0": (0.62, 0.0, 0.08),  # tray lip and loading holes
    "BoxFolding-v0": (0.0, -0.09, 0.04),  # blank and gripper tips
    "BoxPacking-v0": (0.57, 0.0, 0.05),  # carton between the supplies
    "CamshaftTending-v0": (0.62, -0.40, 0.0),  # upstream pockets and racks
    "ScrewSorting-v0": (0.52, 0.0, 0.05),  # source carton and three bins
}
SIZE = (960, 720)
FRAMING = {"azimuth": 0.0, "elevation": -66.0, "distance": 1.28, "fovy": 45.0}


def exposure(rgb: np.ndarray) -> dict[str, float]:
    """Rec. 709 luma percentiles on rendered bytes and percentages at the RGB limits."""
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    lo, median, hi = np.percentile(y, [5, 50, 95])
    high = rgb == 255
    return {
        "p05": round(float(lo), 2),
        "p50": round(float(median), 2),
        "p95": round(float(hi), 2),
        "black_pct": round(100 * float((rgb == 0).all(axis=-1).mean()), 4),
        "white_pct": round(100 * float(high.all(axis=-1).mean()), 4),
        "any_255_pct": round(100 * float(high.any(axis=-1).mean()), 4),
        **{f"{name}_255_pct": round(100 * float(high[..., i].mean()), 4) for i, name in enumerate("rgb")},
    }


def center(rgb: np.ndarray) -> np.ndarray:
    """Middle half of each axis, a fixed window over the contact area."""
    h, w = rgb.shape[:2]
    return rgb[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]


def capture(task: str, seed: int, out: Path) -> dict:
    import mujoco
    from PIL import Image

    camera = mujoco.MjvCamera()
    camera.lookat[:] = TARGETS[task]
    camera.azimuth = FRAMING["azimuth"]
    camera.elevation = FRAMING["elevation"]
    camera.distance = FRAMING["distance"]
    with closing(build(task, backend="mujoco")) as env:
        # The free camera inherits the scene's vertical field of view. Never silently change scale.
        if env.sim.model.vis.global_.fovy != FRAMING["fovy"]:
            raise ValueError(f"{task}: unexpected free-camera field of view")
        report = {"robot": env.embodiment.id, "lookat": TARGETS[task]}
        for phase in ("before", "after"):
            if phase == "after":
                env.reset(seed=seed)
            for view, cam in (("top", "top"), ("workspace", camera)):
                rgb = env.sim.render(cam, *SIZE)
                name = f"{view}-{phase}"
                Image.fromarray(rgb).save(out / f"{task}-{name}.png")
                report[name] = exposure(rgb)
                if view == "workspace":
                    report[f"center-{phase}"] = exposure(center(rgb))
    return report


def space_grotesk(size: int, weight: int = 500):
    from PIL import ImageFont

    package = Path(__file__).resolve().parents[1]
    fonts = package / "fonts"
    if not fonts.is_dir():
        fonts = package.parent / "docs/site/fonts"
    font = ImageFont.truetype(fonts / "SpaceGrotesk.ttf", size)
    font.set_variation_by_axes([weight])
    return font


def contact_sheet(out: Path, reports: dict, seed: int) -> None:
    from PIL import Image, ImageDraw

    w, h, gap, bar = 400, 300, 8, 32
    cols = ("top-before", "top-after", "workspace-before", "workspace-after")
    sheet = Image.new("RGB", (4 * (w + gap) + gap, bar + len(reports) * (h + bar + gap)), "#f3f3f1")
    draw = ImageDraw.Draw(sheet)
    accent = "#346385"
    font = space_grotesk(16)
    for j, name in enumerate(cols):
        view, phase = name.split("-")
        label = "as built" if phase == "before" else f"reset (seed {seed})"
        draw.text((gap + j * (w + gap), 9), f"{view.upper()}   /   {label}", font=font, fill="#171817")
    for i, (task, report) in enumerate(reports.items()):
        y = bar + i * (h + bar + gap)
        for j, name in enumerate(cols):
            x = gap + j * (w + gap)
            with Image.open(out / f"{task}-{name}.png") as frame:
                sheet.paste(frame.resize((w, h), Image.Resampling.LANCZOS), (x, y))
            if name.startswith("workspace"):
                # Mark the measured region on thumbnails only.
                for dx in (-1, 1):
                    for dy in (-1, 1):
                        u, v = x + w // 2 + dx * w // 4, y + h // 2 + dy * h // 4
                        draw.line([(u - dx * 9, v), (u, v), (u, v - dy * 9)], fill=accent, width=2)
        draw.text((gap, y + h + 7), f"{task}   /   {report['robot']}", font=font, fill="#171817")
        stats = report["center-after"]
        text = (
            f"Reset center    |    Luma p05/50/95   {stats['p05']:.0f} / {stats['p50']:.0f} / {stats['p95']:.0f}"
            f"    |    white {stats['white_pct']:.2f}%    |    any at 255  {stats['any_255_pct']:.2f}%"
        )
        draw.text((gap + 2 * (w + gap), y + h + 7), text, font=font, fill=accent)
    sheet.save(out / "sheet.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/visual-qa"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reports = {task: capture(task, args.seed, args.out) for task in TARGETS}
    summary = {"seed": args.seed, "size": SIZE, "workspace": FRAMING, "tasks": reports}
    (args.out / "exposure.json").write_text(json.dumps(summary, indent=2) + "\n")
    contact_sheet(args.out, reports, args.seed)
    print("Saved", args.out / "sheet.png", "and", args.out / "exposure.json")


if __name__ == "__main__":
    main()
