"""Render the five YAM work orders for the README from a checkout with MuJoCo.

    python -m deploybench.scripts.readme_cover
    python -m deploybench.scripts.readme_cover --seconds 10 --out /tmp/cover.webp

Each column shows the same instant from the workcell, overhead and left wrist
cameras. The default times highlight a manipulation in each seed 0 episode.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

CAPTURE_SECONDS = {
    "ArtichokeLoading-v0": 5.0,
    "BoxPacking-v0": 30.0,
    "ScrewSorting-v0": 2.0,
    "CamshaftTending-v0": 13.0,
    "BoxFolding-v0": 2.0,
}


def render_column(task_id: str, seconds: float, size: tuple[int, int], seed: int):
    """Step one expert once per control tick, then render all three views."""
    from deploybench.evaluation.design import ROBOT
    from deploybench.evaluation.orders import preview_config, preview_expert
    from deploybench.observations import YAM_CAMERAS
    from deploybench.registry import make

    env = make(task_id, allow_development=True, robot=ROBOT, task_cfg=preview_config(task_id))
    try:
        obs, _ = env.reset(seed=seed)
        controller = preview_expert(task_id)
        controller.reset(env, obs)
        for _ in range(round(seconds * env.metadata["control_hz"])):
            obs, *_ = env.step(controller.act(obs))
        cameras = ("overview", YAM_CAMERAS["overhead"], YAM_CAMERAS["wrist_l"])
        return [env.render(camera, *size) for camera in cameras]
    finally:
        env.close()


def collage(columns, size: tuple[int, int], title: str):
    """Label columns once and keep the camera images unobstructed."""
    from PIL import Image, ImageDraw

    from deploybench.scripts._typography import space_grotesk

    w, h = size
    gap = round(w * 0.02)
    heading = round(w * 0.18) if title else 0
    top = heading + round(w * 0.19)
    width = len(columns) * (w + gap) + gap
    height = top + len(columns[0][1]) * (h + gap)
    img = Image.new("RGB", (width, height), "#101820")
    draw = ImageDraw.Draw(img)
    if title:
        draw.text((gap, gap), title, fill="white", font=space_grotesk(round(w * 0.13), 570), anchor="lt")
    label = space_grotesk(round(w * 0.078), 550)
    for c, (name, frames) in enumerate(columns):
        x = gap + c * (w + gap)
        draw.text((x + w // 2, (top + heading) // 2), name, fill="#f5f7fa", font=label, anchor="mm")
        for r, frame in enumerate(frames):
            img.paste(Image.fromarray(frame), (x, top + r * (h + gap)))
    return img


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("docs/img/cover.webp"))
    parser.add_argument("--seconds", type=float, help="Override the capture time for all work orders.")
    parser.add_argument("--width", type=int, default=368)
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--title", default="")
    args = parser.parse_args(argv)
    from deploybench.evaluation.design import PREVIEW_ORDERS
    from deploybench.registry import spec

    columns = []
    for task_id in PREVIEW_ORDERS:
        seconds = CAPTURE_SECONDS[task_id] if args.seconds is None else args.seconds
        print(f"rendering {task_id} at {seconds} s", flush=True)
        frames = render_column(task_id, seconds, (args.width, args.height), args.seed)
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", spec(task_id).name)
        columns.append((name, frames))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collage(columns, (args.width, args.height), args.title).save(args.out, quality=86, method=6)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
