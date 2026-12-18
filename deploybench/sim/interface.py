"""Contracts shared by tasks, robots (embodiments) and simulation backends.

Conventions:
- world frame z up, metres, seconds; quaternions are (w, x, y, z);
- one environment per backend instance (no batching here);
- every name (joint, body, site, camera) is the fully qualified name in the compiled scene;
  robots attached to a scene get the prefix given by :attr:`Embodiment.prefix`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

# MuJoCo Menagerie revision every embodiment is validated against (google-deepmind/mujoco_menagerie,
# main @ 2026-11-27). Changing it can change results: bump task versions that use it.
MENAGERIE_COMMIT = "79a68d43c43bf2a2b281495be4c0fe7759506db2"


@dataclass(frozen=True)
class ArmSpec:
    """One manipulator arm (+ end effector) of an embodiment, in robot-local names."""

    name: str  # "arm", "left", "right"
    joints: tuple[str, ...]  # arm joint names, base to tip
    tcp_site: str  # site at the tool centre point (between the fingertips)
    gripper_actuator: str | None = None  # actuator commanding the gripper
    gripper_range: tuple[float, float] = (0.0, 1.0)  # actuator ctrl for (open, closed)
    max_joint_speed: float = 2.0  # rad/s, enforced by the controller (real-hardware limit)
    max_gripper_width: float | None = None  # m, widest graspable object


@dataclass(frozen=True)
class Embodiment:
    """A robot from MuJoCo Menagerie (plus optional gripper attachments), ready to mount in a scene.

    ``mjcf`` is a path relative to the Menagerie checkout (e.g. ``franka_emika_panda/panda_nohand.xml``).
    Attachments mount other Menagerie models (e.g. a Robotiq 2F-85) onto a robot site.

    ``mount`` is the card root pose relative to the support plane, +x towards the machine,
    +z up. The station frame sits on the deck or, for a floor-mounted card, on the floor.
    The mount includes any adapter thickness. ``instances`` places several copies of ``mjcf`` (each with its own
    ``attachments``) under one root, e.g. two single arms making a bimanual robot; empty means one
    copy whose model frame is the card root. The card-root frame is the robot frame of
    ``sim.ik.ArmIK``.

    Names in ``arms`` and ``extra`` are robot-local and include the instance prefix
    (``left/joint1``); an attachment's parent site and prefix are relative to each copy.
    """

    id: str  # e.g. "i2rt_yam_bimanual", "franka_fr3_duo_robotiq2f85"
    mjcf: str
    arms: tuple[ArmSpec, ...]
    attachments: tuple[tuple[str, str, str], ...] = ()  # (menagerie_mjcf, parent_site, prefix)
    instances: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = ()
    # ^ (prefix, pos, quat wxyz) of each copy of ``mjcf`` in the card-root frame, e.g. ("left/", ...)
    mount: tuple[tuple[float, float, float], tuple[float, float, float, float]] = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
    )
    # ^ (pos, quat wxyz) of the card root on the robot station (station frame)
    prefix: str = "robot/"
    license: str = "unverified"  # SPDX id of the Menagerie model(s), from their LICENSE files
    menagerie_commit: str = MENAGERIE_COMMIT
    notes: str = ""
    extra: dict = field(default_factory=dict, compare=False)

    @property
    def bimanual(self) -> bool:
        return len(self.arms) == 2


@runtime_checkable
class SimBackend(Protocol):
    """The minimal physics interface a task's process logic needs."""

    name: str  # e.g. "mujoco"
    dt: float  # physics step (s)

    def step(self, n: int = 1) -> None: ...

    def time(self) -> float: ...

    def set_time(self, t: float) -> None:
        """Restart the sim clock (a reset settles the scene first, then the session starts at t = 0)."""

    def reset(self) -> None:
        """Return to the freshly built state (no solver state carried over: same seed, same session)."""

    def contacts(self) -> list[tuple[str, str]]:
        """Body-name pairs in contact now (e.g. to check that a robot rest pose touches nothing)."""

    # task machinery joints (e.g. the peeler plate hinge)
    def joint_position(self, joint: str) -> float: ...

    def joint_velocity(self, joint: str) -> float: ...

    def set_joint_state(self, joint: str, q: float, qd: float = 0.0) -> None: ...

    def drive_joint(self, joint: str, q_target: float, qd_target: float = 0.0) -> None:
        """Command a stiff position(+velocity) servo on a machine joint (held until changed)."""

    # free rigid bodies (e.g. artichokes)
    def body_poses(self, bodies: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) positions and (N, 4) wxyz quaternions of the bodies' frames."""

    def set_body_pose(self, body: str, pos: np.ndarray, quat: np.ndarray) -> None:
        """Teleport a free body and zero its velocity."""

    def set_body_visible(self, body: str, visible: bool) -> None: ...

    def body_speeds(self, bodies: Sequence[str]) -> np.ndarray:
        """(N,) largest absolute linear or angular velocity component of each free body (0 while asleep)."""

    def set_sleep_tolerance(self, tolerance: float) -> float:
        """Set the speed below which resting islands fall asleep (m/s); returns the previous value."""

    # robot
    def robot_joint_positions(self, joints: Sequence[str]) -> np.ndarray: ...

    def set_robot_joint_targets(self, joints: Sequence[str], q: np.ndarray) -> None: ...

    def set_actuator(self, actuator: str, value: float) -> None: ...

    def site_pose(self, site: str) -> tuple[np.ndarray, np.ndarray]: ...

    def render(self, camera: str, width: int = 640, height: int = 480) -> np.ndarray: ...

    def close(self) -> None: ...
