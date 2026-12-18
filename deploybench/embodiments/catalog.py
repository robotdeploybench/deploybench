"""Embodiment cards: the robots a task scene can mount.

A card names Menagerie MJCF files at :data:`~deploybench.sim.interface.MENAGERIE_COMMIT`, the
grippers attached to them, the arms (joints, TCP site, gripper actuator, speed caps) and the
licence read from each used folder's ``LICENSE`` file. Nothing here imports a simulator:
:mod:`deploybench.embodiments.build` turns a card into a ``mujoco.MjSpec``.

All names are robot-local, i.e. as they appear in ``build.robot_spec(card)``: Menagerie names with
the instance and attachment prefixes applied, without ``Embodiment.prefix`` (added when mounted in
a scene).

The standard T-slot deck spans x from -0.06 to 0.30 m (+x towards the machine) and
0.92 m along y, centred. The YAM bases stand on the deck. Each Panda has its own
adapter plate. The FR3 Duo uses the floor as its mounting plane. ALOHA mounts on its bench.

``Embodiment.extra`` keys used by the workcell, model builder and IK:

- ``"floor_mounted"``: use the floor pose and omit the auxiliary station table;
- ``"adapter_half_size"``: deck plate half-extents in x and y, with thickness given by mount z;
- ``"position_servos"``: arm actuator names mapped to (kp, kv) position controller gains;
- ``"camera_quats"``: camera names in each MJCF copy mapped to local orientations (wxyz);
- ``"home_key"``: Menagerie keyframe holding the home pose (stripped from the built spec);
- ``"tcp"``: ``{arm: (parent_body, pos, quat_wxyz)}`` where the arm's TCP site is added. It sits
  centred between the finger pads at full opening, with z along the approach direction (palm to
  fingertips) and y along the closing axis, so every robot shares one tool-frame convention;
- ``"pads"``: ``{arm: (finger_a_geoms, finger_b_geoms)}``, the contact geoms of each finger
  (opening measurement, grasp checks);
- ``"joint_speed_limits"``: ``{joint: rad/s}``, per-joint caps stricter than
  ``ArmSpec.max_joint_speed`` (the controller enforces the smaller of the two).
- ``"home_pose"``: ``{joint: value}`` home for models without a keyframe (instead of ``"home_key"``);
"""

from __future__ import annotations

from deploybench.assets.robots.aloha.card import ALOHA_BIMANUAL
from deploybench.assets.robots.franka_fr3.card import FRANKA_FR3_DUO_ROBOTIQ2F85
from deploybench.assets.robots.franka_panda.card import PANDA_PAIR
from deploybench.assets.robots.kuka.card import KUKA_PAIR
from deploybench.assets.robots.ur5e.card import UR5E_PAIR
from deploybench.assets.robots.yam.card import I2RT_YAM_BIMANUAL
from deploybench.sim.interface import Embodiment

# The base set: the reference robot first. Further cards are added when a task needs them.
_CARDS: dict[str, Embodiment] = {e.id: e for e in (I2RT_YAM_BIMANUAL, FRANKA_FR3_DUO_ROBOTIQ2F85)}
_WORKCELL_CARDS = {card.id: card for card in (ALOHA_BIMANUAL, PANDA_PAIR, KUKA_PAIR, UR5E_PAIR)}


def ids() -> tuple[str, ...]:
    """Ids of the embodiments on a standard single station, reference robot first."""
    return tuple(_CARDS)


def workcell_ids() -> tuple[str, ...]:
    """Ids of the cards requiring a specific workcell."""
    return tuple(_WORKCELL_CARDS)


def ids_for_task(task_id: str) -> tuple[str, ...]:
    """Compatible cards in reference-first order, including workcell-specific mounts."""
    if task_id in ("ArtichokeLoading-v0", "ScrewSorting-v0"):
        return (I2RT_YAM_BIMANUAL.id,)
    if task_id == "BoxFolding-v0":
        return ALOHA_BIMANUAL.id, I2RT_YAM_BIMANUAL.id
    if task_id == "CamshaftTending-v0":
        return I2RT_YAM_BIMANUAL.id, PANDA_PAIR.id, KUKA_PAIR.id
    if task_id == "BoxPacking-v0":
        return (*ids(), UR5E_PAIR.id)
    return ids()


def get(embodiment_id: str) -> Embodiment:
    """The card for ``embodiment_id``."""
    try:
        return {**_CARDS, **_WORKCELL_CARDS}[embodiment_id]
    except KeyError:
        known = ", ".join((*_CARDS, *_WORKCELL_CARDS))
        raise KeyError(f"unknown embodiment {embodiment_id!r}; known: {known}") from None
