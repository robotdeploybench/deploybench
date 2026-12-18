"""Simulator-free description of a task as a reinforcement-learning environment.

An :class:`EnvSpec` states what an agent sees (observation layout), what it commands (action layout), what it is
rewarded for, and when an episode ends, without importing a simulator. Each task fills one in
(``deploybench.tasks.<name>.envspec``, registered as ``TaskSpec.env_spec``), its docs page shows it
(``python -m deploybench.tasks.common.envspec <task_id>``), and the optional Gymnasium adapter (``deploybench.integrations.gymnasium``) builds
its spaces from it. Tests check the declared layout against what a real ``reset`` and ``step`` return.

Shapes are written symbolically (``"(n_arms, 3)"``) and resolved with the symbols of a built environment:
``n_arms`` and ``n_joints`` come from the robot card, the rest from the task (``pool``, ``holes``, ...).
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ViewSpec:
    """The task-specific part of the viewer: controller, camera insets, camera pose and the scoreboard."""

    env_module: str  # module with ``CONTROL_DT`` and ``make_env``
    expert: str  # "module:factory" of the default controller
    level_experts: dict[str, str] = field(default_factory=dict)  # protocol level -> its own expert, where one exists
    cameras: tuple[tuple[str, str], ...] = ()  # (camera name, label), left to right; empty: plain viewer, no insets
    lookat: tuple[float, float, float] = (0.55, 0.0, 0.05)  # viewer camera target (m)
    distance: float = 1.8
    azimuth: float = -35.0
    elevation: float = -30.0
    zoom: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)  # camera -> kept (l, t, r, b)
    tally: tuple[str, ...] = ()  # scoreboard counters, in display order
    # event -> optional line to print; updates the counters in place
    on_event: Callable[[dict, dict[str, int]], str | None] = lambda event, tally: None  # noqa: E731
    robot_cameras: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)  # robot id -> cameras
    reference_robot_only: bool = True  # the insets need the cameras of the reference robot


@dataclass(frozen=True)
class Field:
    """One entry of the observation dict."""

    name: str
    shape: str  # symbolic, e.g. "()" for a scalar, "(n_arms, 3)"
    dtype: str  # "float" | "int" | "bool"
    unit: str
    description: str
    privileged: bool = False  # simulator state a camera policy would not have (the evaluation track decides)

    def resolve(self, symbols: Mapping[str, int]) -> tuple[int, ...]:
        """The concrete shape: the symbolic one evaluated with ``symbols`` (names and integers only)."""
        value = _eval_shape(ast.parse(self.shape, mode="eval").body, symbols)
        return (value,) if isinstance(value, int) else tuple(value)


def _eval_shape(node: ast.AST, symbols: Mapping[str, int]):
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return int(symbols[node.id])
    if isinstance(node, ast.Tuple):
        return tuple(_eval_shape(e, symbols) for e in node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _eval_shape(node.left, symbols) * _eval_shape(node.right, symbols)
    raise ValueError(f"unsupported shape expression: {ast.dump(node)}")


# the proprioception every task reports for any robot card
ROBOT_FIELDS = (
    Field("time", "()", "float", "s", "simulated time since reset"),
    Field("robot_qpos", "(n_joints,)", "float", "rad or m", "measured joint positions of the robot"),
    Field("robot_qpos_cmd", "(n_joints,)", "float", "rad or m", "joint targets the IK last commanded"),
    Field("tcp_pos", "(n_arms, 3)", "float", "m", "tool-centre-point position of each arm (world frame)"),
    Field("tcp_quat", "(n_arms, 4)", "float", "-", "tool orientation of each arm (world frame, wxyz)"),
    Field("gripper_cmd", "(n_arms,)", "float", "-", "last gripper command of each arm (-1 open, +1 closed)"),
)


@dataclass(frozen=True)
class ActionSpec:
    """The action: one tool-pose target and one gripper command per arm, every control step."""

    per_arm: int = 8
    layout: str = "per arm in card order: target TCP position (3, world frame, m), orientation (4, wxyz), gripper (1)"
    gripper: str = "-1 = open, +1 = closed; values in between set the opening"
    pos_low: tuple[float, float, float] = (-1.5, -1.5, -1.0)  # m: the box of the declared space, not a reach limit
    pos_high: tuple[float, float, float] = (1.5, 1.5, 1.5)
    none_holds: str = "None keeps the current joint targets (env.hold_action() returns the current pose as an action)"
    rate_hz: float = 20.0


@dataclass(frozen=True)
class RewardSpec:
    """Reward and the events it counts. It never changes the judged metrics, which come from the event log."""

    description: str
    plus: tuple[str, ...]  # event types (or ``type:result``) that add 1
    minus: tuple[str, ...] = ()  # event types (or ``type:result``) that subtract 1

    def of(self, events: Iterable[dict]) -> float:
        """The reward of one step from its events: what the environments compute, written once."""
        total = 0.0
        for e in events:
            key, full = e.get("type"), f"{e.get('type')}:{e.get('result')}"
            total += (key in self.plus or full in self.plus) - (key in self.minus or full in self.minus)
        return total


@dataclass(frozen=True)
class EnvSpec:
    task_id: str
    observation: tuple[Field, ...]
    reward: RewardSpec
    action: ActionSpec = field(default_factory=ActionSpec)
    termination: str = "never: a session has no horizon and no implicit reset (terminated is always False)"
    truncation: str = (
        "never by the environment (a session is one unbroken stretch of machine time); the Gymnasium adapter's "
        '`episode_s=<seconds>` or `episode_s="protocol"` (the protocol\'s session_s) sets a fixed-length episode '
        '(truncated=True, `info["TimeLimit.truncated"]`), default never'
    )
    determinism: str = "all randomness comes from reset(seed): the same seed and actions give the same events"
    latency: str = "paused_world: the world waits while the controller computes"
    symbols: tuple[str, ...] = ()  # task symbols the shapes use besides n_arms and n_joints

    def shapes(self, symbols: Mapping[str, int]) -> dict[str, tuple[int, ...]]:
        return {f.name: f.resolve(symbols) for f in self.observation}

    def names(self, privileged: bool = True) -> tuple[str, ...]:
        return tuple(f.name for f in self.observation if privileged or not f.privileged)

    def markdown(self) -> str:
        """The tables of the task page: observation, action, reward, termination."""
        lines = ["| Observation | Shape | Type | Unit | Meaning |", "|---|---|---|---|---|"]
        for f in self.observation:
            tag = " (privileged)" if f.privileged else ""
            lines.append(f"| `{f.name}` | `{f.shape}` | {f.dtype} | {f.unit} | {f.description}{tag} |")
        a = self.action
        lines += [
            "",
            f"- **Action:** a flat float array of `{a.per_arm} * n_arms` numbers at {a.rate_hz:g} Hz; {a.layout}. "
            f"Gripper: {a.gripper}. {a.none_holds}.",
            f"- **Reward:** {self.reward.description} Counts events `{', '.join(self.reward.plus)}`"
            + (f" and subtracts `{', '.join(self.reward.minus)}`" if self.reward.minus else "")
            + ".",
            f"- **Termination:** {self.termination}.",
            f"- **Truncation:** {self.truncation}.",
            f"- **Determinism:** {self.determinism}.",
            f"- **Latency:** {self.latency}.",
        ]
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """``python -m deploybench.tasks.common.envspec <task_id>``: print the markdown of a task's environment spec."""
    from deploybench.core.registry import _resolve, registered_tasks, spec

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in registered_tasks():
        print("usage: python -m deploybench.tasks.common.envspec <task_id>   tasks: " + ", ".join(registered_tasks()))
        return 2
    task = spec(args[0])
    if not task.env_spec:
        print(f"{args[0]} declares no env_spec")
        return 1
    print(_resolve(task.env_spec).markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
