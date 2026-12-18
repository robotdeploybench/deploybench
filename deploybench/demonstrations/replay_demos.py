"""Replay recorded demonstrations, with other cameras or image sizes, and check each against its source.

    python -m deploybench.demonstrations.replay_demos runs/demos/artichoke/seed00000 --out runs/demos/artichoke_wide \
        --cameras video2_wide,top --size 640x480

Every source is a run directory written by ``demonstrations.record_demos``. Its session is rebuilt from ``manifest.json``
(task, seed, length, config, robot, backend) and driven by the recorded actions: the controller that made the demo is
not needed. Each replay is a run of its own in ``<out>/<source folder name>`` with ``demo.npz``, ``frames/`` and
``replay.json``, the comparison with the source. Exit status 1 when a replay does not reproduce its source exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deploybench.tasks.common.demos import replay_demo


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.lower().partition("x")
    try:
        return int(width), int(height)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from None


def report_line(report: dict) -> str:
    """One line for the terminal: identical, or where the replay parts from its source."""
    steps, events = report["steps"], report["events"]
    if report["identical"]:
        return f"identical to the source ({steps[1]} steps, {events[1]} events)"
    parts = []
    if report["first_different_step"] is not None:
        key, diff = max(report["max_abs_diff"].items(), key=lambda kv: kv[1], default=("step count", 0.0))
        parts.append(
            f"state from step {report['first_different_step']} of {steps[0]} (largest difference {diff:.3g} in {key})"
        )
    if not report["events_equal"]:
        parts.append(f"events from #{report['first_different_event']} of {events[0]}")
    if report["arrays_in_one_only"]:
        parts.append(f"arrays in one run only: {', '.join(report['arrays_in_one_only'])}")
    note = "" if report["exact_actions"] else " (the source keeps rounded actions: record it again for an exact replay)"
    return "DIFFERS from the source: " + "; ".join(parts) + note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", type=Path, help="demo run directories (manifest.json and demo.npz)")
    parser.add_argument("--out", required=True, type=Path, help="folder that receives one run directory per source")
    parser.add_argument("--cameras", help="comma-separated camera names (default: the cameras of the source)")
    parser.add_argument("--video-camera", help="also reconstruct video.mp4 from this scene camera")
    parser.add_argument("--size", type=_size, metavar="WIDTHxHEIGHT", help="image size (default: that of the source)")
    parser.add_argument("--no-images", action="store_true", help="state and actions only")
    parser.add_argument(
        "--ignore-fingerprint",
        action="store_true",
        help="replay a demo of another version of the task definition (expect it to differ)",
    )
    args = parser.parse_args(argv)
    names = [source.resolve().name for source in args.sources]
    if len(set(names)) != len(names):
        parser.error("two sources have the same folder name: replay them into different --out folders")
    cameras = () if args.no_images else (tuple(args.cameras.split(",")) if args.cameras else None)
    identical = True
    for source, name in zip(args.sources, names, strict=True):
        try:
            report = replay_demo(
                source,
                args.out / name,
                cameras=cameras,
                image_size=args.size,
                video_camera=args.video_camera,
                check_fingerprint=not args.ignore_fingerprint,
            )
        except (ValueError, FileExistsError, FileNotFoundError) as error:
            raise SystemExit(str(error)) from error
        identical &= report["identical"]
        print(f"{name}: {report_line(report)}", flush=True)
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
