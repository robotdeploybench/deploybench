"""Record scripted (or any controller's) demonstrations, one verifiable run per seed.

    python -m deploybench.demonstrations.record_demos ArtichokeLoading-v0 --out runs/demos/artichoke \
        --seeds 0:2 --seconds 20

Each task's reference expert is its default controller; ``--controller module:factory`` overrides it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from deploybench.cli import check_robot_choice
from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.sim import BACKENDS
from deploybench.tasks.common.demos import DemoRecorder
from deploybench.tasks.common.runner import level_config, make_controller


class _TaskRecorder(DemoRecorder):
    """Use the workcell camera and only wrists actually mounted on this robot."""

    def reset(self, env, obs):
        if self.cameras:
            self.cameras = (
                *self.cameras,
                *(c for c in env.scene.cameras if "wrist_cam" in c and c not in self.cameras),
            )
        super().reset(env, obs)


_CONTEXT = {
    "ArtichokeLoading-v0": "video2_wide",
    "BoxFolding-v0": "cam_front",
    "BoxPacking-v0": "top",
    "CamshaftTending-v0": "front",
    "ScrewSorting-v0": "head",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task_id", choices=registered_tasks())
    parser.add_argument("--out", required=True, type=Path, help="folder that receives one run directory per seed")
    parser.add_argument("--seeds", default="0:1", help="first:last, last excluded")
    parser.add_argument("--robot", help="robot card (default: task reference)")
    parser.add_argument("--backend", choices=BACKENDS, default="mujoco", help="physics solver")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument(
        "--controller",
        help="hold, random, expert_video (BoxFolding with ALOHA only) or module:factory. "
        "Omit to use the task's scripted expert.",
    )
    parser.add_argument("--level", help="protocol level, e.g. L1 or L2")
    parser.add_argument("--no-images", action="store_true", help="state and actions only")
    args = parser.parse_args(argv)
    task = spec(args.task_id)
    check_robot_choice(task.id, args.robot)
    if args.backend not in task.backends:
        parser.error(f"{task.id} does not support {args.backend}")
    view = _resolve(task.viewer)
    expert = view.level_experts.get(args.level, view.expert)
    run_session = _resolve(task.runner)
    cameras = () if args.no_images else (_CONTEXT.get(task.id, "overview"),)

    cfg = level_config(args.task_id, args.level) if args.level else None
    first, last = (int(x) for x in args.seeds.split(":"))
    for seed in range(first, last):
        run_dir = args.out / f"seed{seed:05d}"
        recorder = _TaskRecorder(make_controller(args.controller or expert), run_dir, cameras)
        run_session(
            run_dir,
            seconds=args.seconds,
            seed=seed,
            controller=recorder,
            robot=args.robot,
            backend=args.backend,
            task_cfg=cfg,
        )
        print(f"seed {seed}: {recorder.save()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
