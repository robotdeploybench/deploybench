"""Bind the reusable work-cell model to the BoxFolding-v0 process.

Physical model construction lives in ``assets.scenes.box_folding.workcell``. This adapter only supplies the process
bindings (names of the box's panels, creases and locks, the blank's spot, which robot body belongs to which arm).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import mujoco

from deploybench.assets.objects.folding_box.model import FOLLOWERS, HINGES
from deploybench.assets.scenes.box_folding.blueprint import CAMERAS, REST_POSES
from deploybench.assets.scenes.box_folding.workcell import (
    PREFIX,
    SOLVER,
    SceneModel,
    build_model,
    rest_pose,
    robot_contacts,
    robot_mount_pose,
    robot_self_contacts,
    set_robot_rest,
)
from deploybench.sim.interface import Embodiment
from deploybench.tasks.box_folding.config import SIM_DT, BoxFoldingConfig
from deploybench.tasks.box_folding.dynamics import ProcessBindings

__all__ = [
    "CAMERAS",
    "REST_POSES",
    "SOLVER",
    "SceneInfo",
    "build_scene",
    "rest_pose",
    "robot_contacts",
    "robot_mount_pose",
    "robot_self_contacts",
    "set_robot_rest",
]


@dataclass(frozen=True, eq=False)
class SceneInfo(SceneModel):
    """Physical scene metadata plus the task's process bindings."""

    bindings: ProcessBindings = field(kw_only=True)


def _arm_of_body(scene: SceneModel, emb: Embodiment | None) -> dict[str, str]:
    """Robot body -> arm name, by the arm's name as a token of the body name (``robot/left/gripper_base``, ``link_left_arm_6``)."""
    if emb is None:
        return {}
    out = dict.fromkeys(scene.robot_bodies, "robot")
    for body in scene.robot_bodies:
        tokens = set(re.split(r"[^a-z0-9]+", body.removeprefix(emb.prefix).lower()))
        for arm in emb.arms:
            if arm.name.lower() in tokens:
                out[body] = arm.name
                break
    return out


def build_scene(
    task_cfg: BoxFoldingConfig,
    seed: int = 0,
    robot: Embodiment | None = None,
    robot_rest: Mapping[str, float] | None = None,
) -> tuple[mujoco.MjModel, SceneInfo]:
    """Compose the physical model, then attach the task's process bindings."""
    model, scene = build_model(task_cfg, seed, robot, robot_rest, timestep=SIM_DT)
    bindings = ProcessBindings(
        box=scene.box,
        panels=scene.panels,
        creases=scene.creases,
        locks=scene.locks,
        blank=tuple(float(x) for x in scene.blank_pos),
        park=tuple(float(x) for x in scene.park_pos),
        leaves=scene.leaves,
        corners=tuple(
            (f"{PREFIX}_jf_{leaf}", HINGES.index(drive)) for leaf, (_, drive) in FOLLOWERS.items() if "flap" in leaf
        ),
        sides=scene.sides,
        arm_of_body=_arm_of_body(scene, robot),
    )
    metadata = {f.name: getattr(scene, f.name) for f in fields(SceneModel)}
    return model, SceneInfo(**metadata, bindings=bindings)
