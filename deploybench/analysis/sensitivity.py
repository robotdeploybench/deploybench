"""Development-only MuJoCo sensitivity probes on the five reference experts (seed 0)."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from pathlib import Path

import numpy as np

from deploybench.core.fingerprint import digest, fingerprint
from deploybench.core.registry import _resolve, make, spec
from deploybench.tasks.common.runner import make_controller

# Short fixed horizons, long enough to reach first judgments (line warm-up is 21.5 s).
HORIZONS = {
    "ArtichokeLoading-v0": 14,
    "BoxFolding-v0": 36,
    "BoxPacking-v0": 16,
    "CamshaftTending-v0": 42,
    "ScrewSorting-v0": 22,
}
# One factor at a time: contact sliding coefficient multiplier and number of subdivisions.
VARIANTS = {"reference": (1.0, 1), "friction_low": (0.8, 1), "friction_high": (1.2, 1), "half_dt": (1.0, 2)}
CONTROL_DT = 0.05


def _configure(env, variant):
    """Apply to a fresh private model before reset. Rebuild the process with the new integration step."""
    import mujoco

    sim = env.sim
    model = sim.model
    factor, subdivisions = VARIANTS[variant]
    if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE:
        raise ValueError("global contact overrides would mask sliding friction")
    if factor != 1:
        # Both surfaces must change because a maximum or a higher-priority surface can dominate.
        model.geom_friction[:, 0] *= factor
        model.pair_friction[:, :2] *= factor
    if subdivisions != 1:
        sim.dt = model.opt.timestep = sim.dt / subdivisions
        kwargs = {}
        if env.task_id == "ArtichokeLoading-v0":
            kwargs["robot_bodies"] = frozenset(env.scene.robot_bodies)
        if env.task_id == "BoxFolding-v0":
            # Unlike the other four processes the blank reset stores a raw step count.
            env.cfg.blank.settle_steps *= subdivisions
        env.process = type(env.process)(
            env.cfg, sim, env.scene.bindings, env.process.emit, check_dt=CONTROL_DT, **kwargs
        )
        env._steps_per_control = round(CONTROL_DT / sim.dt)
    if not (
        sim.dt == model.opt.timestep == env.process.dt
        and env._steps_per_control == env.process._check_every
        and math.isclose(env._steps_per_control * sim.dt, CONTROL_DT)
        and env.metadata["control_hz"] * CONTROL_DT == 1
    ):
        raise ValueError("inconsistent integration, process or control clock")


class _Telemetry:
    """Count actual live steps, excluding reset and private lookahead worlds."""

    def __init__(self, env):
        self.sim = env.sim
        self.step_backend = self.sim.step
        self.reset_s = self.sim.time()
        self.steps = self.contact_steps = 0
        self.peak_n = self.depth_mm = 0.0
        self.peak_step = self.peak_pair = None
        self.wrench = np.empty(6)
        model = self.sim.model
        self.bodies = [model.body(int(i)).name for i in model.geom_bodyid]
        self.is_robot = np.array([name.startswith(env.embodiment.prefix) for name in self.bodies])
        self.sim.step = self.step

    def step(self, n=1):
        import mujoco

        data = self.sim.data
        for _ in range(n):
            self.step_backend(1)
            self.steps += 1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise FloatingPointError(f"non-finite state at substep {self.steps}")
            touched = False
            for index in range(data.ncon):
                contact = data.contact[index]
                a, b = contact.geom
                if contact.exclude or self.is_robot[a] == self.is_robot[b]:
                    continue
                touched = True
                mujoco.mj_contactForce(self.sim.model, data, index, self.wrench)
                if self.wrench[0] > self.peak_n:
                    self.peak_n = float(self.wrench[0])
                    self.peak_pair = [self.bodies[a], self.bodies[b]]
                    self.peak_step = self.steps
                self.depth_mm = max(self.depth_mm, -1000 * float(contact.dist))
            self.contact_steps += int(touched)

    def check(self, env, obs, tick):
        expected = tick * CONTROL_DT
        times = [self.steps * self.sim.dt, self.sim.time() - self.reset_s, env.process.time, obs["time"]]
        if any(not math.isclose(t, expected, rel_tol=0, abs_tol=1e-8) for t in times):
            raise RuntimeError(f"clock mismatch at tick {tick}: {times}, expected {expected}")


def probe(task_id, variant):
    import mujoco

    task = spec(task_id)
    expert = _resolve(task.viewer).expert
    controller = make_controller(expert)
    with closing(make(task_id, allow_development=True, backend="mujoco")) as env:
        default_dt = env.sim.dt
        _configure(env, variant)
        obs, info = env.reset(seed=0)
        events = list(info["events"])
        controller.reset(env, obs)
        telemetry = _Telemetry(env)
        telemetry.check(env, obs, 0)
        for tick in range(1, round(HORIZONS[task_id] / CONTROL_DT) + 1):
            obs, _, terminated, truncated, info = env.step(controller.act(obs))
            telemetry.check(env, obs, tick)
            events.extend(info["events"])
            if truncated or (terminated and getattr(env, "stop_on_terminated", False)):
                raise RuntimeError("unexpected early termination of short diagnostic")
        finalize = getattr(env.process, "finalize", None)
        if finalize is not None:
            events.extend(finalize())
        events.append({"type": "session_end", "sim_s": env.process.time, "t": env.process.time, "steps": tick})
        summary = _resolve(task.summarizer)(events)
        return {
            "schema": "deploybench.sensitivity/1",
            "diagnostic_only": True,
            "backend": "mujoco",
            "mujoco": mujoco.__version__,
            "task": task_id,
            "default_fingerprint": fingerprint(task_id),
            "variant": variant,
            "sliding_multiplier": VARIANTS[variant][0],
            "seed": 0,
            "robot": env.embodiment.id,
            "expert": expert,
            "expert_version": getattr(controller, "version", None),
            "default_dt_s": default_dt,
            "dt_s": env.sim.dt,
            "control_dt_s": CONTROL_DT,
            "reset_s": round(telemetry.reset_s, 9),
            "physics_steps": telemetry.steps,
            "control_steps": tick,
            "elapsed_s": env.process.time,
            "score_window_s": summary["window_s"],
            "contact_s": round(telemetry.contact_steps * env.sim.dt, 9),
            "peak_normal_N": telemetry.peak_n,
            "peak_physics_step": telemetry.peak_step,
            "peak_body_pair": telemetry.peak_pair,
            "max_overlap_mm": telemetry.depth_mm,
            "warnings": int(sum(env.sim.data.warning.number)),
            "counts": summary["counts"],
            "events_sha256": digest(events),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=HORIZONS, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    for task in args.task or HORIZONS:
        for variant in VARIANTS:
            result = probe(task, variant)
            with (args.out / f"{task}-{variant}.json").open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
            print(task, variant, result["counts"], flush=True)


if __name__ == "__main__":
    main()
