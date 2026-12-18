"""Native policies exposed by both the single-task CLI and batch evaluation."""

from dataclasses import dataclass
from importlib import import_module

from deploybench.core.registry import TaskSpec


@dataclass(frozen=True)
class PolicySpec:
    help: str
    options: tuple[str, ...] = ()
    robots: tuple[str, ...] = ("i2rt_yam_bimanual",)
    max_horizon: int | None = 20  # None for remote policies without local replanning.

    def compatible_robots(self, task: TaskSpec) -> tuple[str, ...]:
        """Return compatible mounts in task reference order."""
        return tuple(robot for robot in task.robots if robot in self.robots)

    def select_robot(self, task: TaskSpec, robot: str | None = None) -> str:
        choices = self.compatible_robots(task)
        if not choices:
            raise ValueError(f"No compatible robot for {task.id} and this policy")
        if robot is not None and robot not in choices:
            raise ValueError(f"Unsupported robot {robot!r} for {task.id} and this policy. Choose from {choices}")
        return robot or choices[0]


POLICIES = {
    "dream1": PolicySpec(
        "run Dream-1 inference on a simulated bimanual robot",
        ("checkpoint",),
        robots=(
            "i2rt_yam_bimanual",
            "aloha_bimanual",
            "franka_fr3_duo_robotiq2f85",
            "ur5e_pair_robotiq2f85",
            "franka_panda_pair_robotiq2f85",
            "kuka_iiwa14_pair_robotiq2f85",
        ),
        max_horizon=None,
    ),
    "molmoact2": PolicySpec("run local MolmoAct2 inference on simulated bimanual YAM"),
    "pi05": PolicySpec("run local OpenPI pi05_base inference on simulated bimanual YAM", ("openpi_python",)),
    "groot": PolicySpec(
        "run NVIDIA GR00T N1.7 on simulated bimanual YAM",
        ("groot_python", "checkpoint", "revision", "offline"),
        max_horizon=27,
    ),
    "lingbot": PolicySpec(
        "run RobbyAnt LingBot-VLA v2 6B on simulated bimanual YAM",
        ("lingbot_python", "lingbot_root", "revision", "offline"),
    ),
    "g05": PolicySpec("run Galaxea G0.5 locally", max_horizon=21),
}


def load_runner(name):
    """Import only the selected policy, keeping model dependencies optional."""
    if name not in POLICIES:
        raise ValueError(f"Unknown policy {name!r}")
    return getattr(import_module(f"deploybench.policies.{name}.runner"), f"run_{name}")
