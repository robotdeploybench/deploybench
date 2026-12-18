"""One native session per Inspect trial, including the native event writer and judge."""

from importlib import import_module
from pathlib import Path

import numpy as np
from inspect_robots.embodiment import AUTO_RESET, RESETTABLE, SEEDABLE, EmbodimentBase, EmbodimentInfo
from inspect_robots.scene import Scene
from inspect_robots.scorer import Score
from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace
from inspect_robots.task import Task
from inspect_robots.types import Observation, StepResult

from deploybench.cli import check_robot_choice, verify_run
from deploybench.core.observations import ALOHA_CAMERAS, YAM_CAMERAS, proprio
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.tasks.common.runner import controller_card, controller_steps, level_config, protocol_seconds

from .policy import decode

METRICS = {
    "BoxFolding-v0": "folded_per_min",
    "BoxPacking-v0": "boxes_per_min",
    "ArtichokeLoading-v0": "loads_per_min",
    "CamshaftTending-v0": "loaded_per_min",
    "ScrewSorting-v0": "sorted_per_min",
}
DEFAULT_TASK = "BoxFolding-v0"


class NativeScore:
    def __init__(self, task_id):
        self.task_id = task_id
        self.name = METRICS[task_id]

    def __call__(self, record, target):
        path = Path(record.steps[-1].result.info["native_run"])
        record.metadata.update(
            physics_seed=int(record.scene_id), trial_seed=record.seed, epoch=record.epoch, native_run=str(path)
        )
        ok, errors = verify_run(path)
        if not ok:
            raise ValueError(f"invalid native evidence: {errors}")
        manifest, events, summary = read_run(path)
        if manifest["task_id"] != self.task_id or manifest["protocol"]["seed"] != record.metadata["physics_seed"]:
            raise ValueError("native run does not match scene")
        metrics = summary["metrics"]
        record.metadata["counts"] = summary["counts"]
        value = float(metrics[self.name])
        if not np.isfinite(value):
            raise ValueError(f"undefined native metric {self.name}")
        return Score(value, explanation=str(path))


class _Port:
    """Supply native manifest and status hooks. Only Inspect requests actions."""

    def __init__(self, agent):
        self.agent = agent
        self.card = controller_card(agent)

    def reset(self, env, obs):
        self.agent.state = "reset"

    @property
    def state(self):
        return self.agent.state

    def stats(self):
        return self.agent.stats()

    def act(self, obs):
        raise RuntimeError("send commands through the step iterator")


class NativeEmbodiment(EmbodimentBase):
    def __init__(self, agent, out, *, robot=None, level=None, seconds=None, vision=False, control_mode="eef_abs_pose"):
        self.control_mode = control_mode
        self.task_id = agent.task_id
        task = spec(self.task_id)
        self.out = Path(out)
        check_robot_choice(self.task_id, robot)
        self.robot = robot
        self.level = level
        self.protocol = _resolve(task.protocol)
        self.defaults = _resolve(task.config)
        self.summarize = _resolve(task.summarizer)
        self.env_module = import_module(task.entry_point.split(":")[0])
        self.dt = self.env_module.CONTROL_DT
        self.seconds = protocol_seconds(self.protocol, self._config().to_dict()) if seconds is None else seconds
        if not np.isfinite(self.seconds) or self.seconds <= 0 or self.dt != 0.05:
            raise ValueError("expected a positive duration and 20 Hz control")
        self.steps = max(1, round(self.seconds / self.dt))
        self.session = None
        self.attempt = 0
        fields = _resolve(task.env_spec).names(privileged=False)
        self.first = self._make()
        env, _ = self.first
        self.dim = env.action_dim
        if control_mode == "eef_abs_pose" and self.dim not in (8, 16):
            self.close()
            raise ValueError(f"unsupported action dimension {self.dim}")
        self.port = _Port(agent)
        self.port.card.config["control_mode"] = control_mode
        self.cameras = {}
        if vision:
            self.cameras = ALOHA_CAMERAS if env.embodiment.id == "aloha_bimanual" else YAM_CAMERAS
            missing = set(self.cameras.values()).difference(env.scene.cameras)
            if missing:
                self.close()
                raise ValueError(f"Missing RGB cameras on {env.embodiment.id}: {sorted(missing)}")
            self.port.card.config.update(
                observation="proprio+rgb", cameras=dict(self.cameras), image_size_wh=[512, 384]
            )
        self.info = EmbodimentInfo(
            name=f"deploybench-{env.embodiment.id}",
            control_hz=20,
            is_simulated=True,
            action_space=self._action_space(env),
            observation_space=ObservationSpace(
                state_keys=frozenset(fields),
                cameras=tuple(CameraSpec(name, height=384, width=512) for name in self.cameras),
            ),
            capabilities=frozenset({SEEDABLE, RESETTABLE, AUTO_RESET}),
            docs=("Absolute poses include a final shared apply flag. Joint and delta commands use native rows."),
        )

    def _action_space(self, env):
        if self.control_mode == "joint_pos":
            labels = tuple(key for arm in env.embodiment.arms for key in (*arm.joints, f"{arm.name}_grip"))
            rotation = "none"
        else:
            absolute = self.control_mode == "eef_abs_pose"
            keys = (
                ("x", "y", "z", "qw", "qx", "qy", "qz", "grip")
                if absolute
                else ("dx", "dy", "dz", "rx", "ry", "rz", "grip")
            )
            labels = tuple(f"{arm}_{key}" for arm in range(self.dim // len(keys)) for key in keys)
            if absolute:
                labels += ("apply_pose",)
            rotation = "quat_wxyz" if absolute else "axis_angle"
        return Box(
            shape=(len(labels),),
            semantics=ActionSemantics(
                control_mode=self.control_mode,
                rotation_repr=rotation,
                gripper="continuous",
                frame="base" if self.control_mode == "joint_pos" else "world",
                dim_labels=labels,
            ),
        )

    def _config(self):
        return self.defaults() if self.level is None else level_config(self.task_id, self.level)

    def _make(self):
        cfg = self._config()
        return self.env_module.make_env(
            robot=self.robot, task_cfg=cfg, backend="mujoco", control_mode=self.control_mode
        ), cfg

    def task(self, seeds, epochs=1):
        seeds = list(seeds)
        if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
            raise ValueError("provide unique nonnegative physics seeds")
        scenes = [
            Scene(
                str(seed),
                spec(self.task_id).description,
                init_seed=seed,
                metadata={"physics_seed": seed, "level": self.level},
            )
            for seed in seeds
        ]
        if epochs < 1:
            raise ValueError("epochs must be positive")
        return Task(self.task_id, scenes, scorer=NativeScore(self.task_id), max_steps=self.steps, epochs=epochs)

    def _observe(self, obs, *, capture=False):
        images = {}
        if capture:
            for camera in self.info.observation_space.cameras:
                name = self.cameras[camera.name]
                images[camera.name] = self.env.render(name, camera.width, camera.height).copy()
        return Observation(
            images=images,
            image_times={key: float(obs["time"]) for key in images},
            state={k: np.asarray(v) for k, v in proprio(self.task_id, obs).items()},
            state_time=float(obs["time"]),
            instruction=self.scene.instruction,
        )

    def reset(self, scene, *, seed=None):
        if scene.init_seed is None:
            raise ValueError("a native physics seed is required")
        if self.session is not None:
            self.session.close()
        self.scene = scene
        self.attempt += 1
        self.path = self.out / "native" / f"{self.attempt:04d}-seed-{scene.init_seed}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.port.card.config["trial_seed"] = seed
        env, cfg = self.first or self._make()
        self.first = None
        self.env = env
        self.session = controller_steps(
            self.path,
            self.seconds,
            scene.init_seed,
            task_id=self.task_id,
            protocol=self.protocol,
            cfg=cfg,
            default_cfg=self.defaults(),
            make_env=lambda: env,
            control_dt=self.dt,
            summarize=self.summarize,
            trace_line=None,
            controller=self.port,
        )
        _, obs = next(self.session)
        return self._observe(obs, capture=True)

    def step(self, action):
        if self.session is None:
            raise RuntimeError("reset required")
        if self.control_mode == "eef_abs_pose":
            command = decode(action, self.dim)
        else:
            command = np.asarray(action.data, dtype=float)
            if command.shape != (self.dim,) or not np.isfinite(command).all():
                raise ValueError("invalid native action")
        try:
            _, obs = self.session.send(command)
        except StopIteration as done:
            self.session = None
            path, obs, terminal = done.value
            return StepResult(
                self._observe(obs),
                terminated=terminal,
                truncated=not terminal,
                termination_reason="native_terminal" if terminal else "max_steps",
                info={"native_run": str(path)},
            )
        return StepResult(
            self._observe(obs, capture=self.control_mode != "eef_abs_pose" or self.port.agent.needs_decision)
        )

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
        if self.first is not None:
            self.first[0].close()
            self.first = None
