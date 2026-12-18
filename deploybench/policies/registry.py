"""Native policies exposed by both the single-task CLI and batch evaluation."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class PolicySpec:
    help: str
    options: tuple[str, ...] = ()
    robot: str = "i2rt_yam_bimanual"
    max_horizon: int | None = 20  # None for remote policies without local replanning.


POLICIES = {
    "dream1": PolicySpec("run Dream-1 inference on a simulated bimanual robot", ("checkpoint",), max_horizon=None),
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
