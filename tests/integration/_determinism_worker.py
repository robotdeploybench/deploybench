"""One-process worker of the determinism tests (RTB-2.6.1, RTB-2.6.2): ``python _determinism_worker.py MODE ...``.

Modes (all write JSON; ``replay`` also writes ``OUT.npz`` with the raw final qpos and qvel):

``initial TASK SEED OUT``
    reset(seed) and write the digest of the whole reset state.
``record TASK SEED STEPS ACTIONS_NPY OUT``
    reset(seed) and drive the task's scripted expert for STEPS control steps, saving its actions.
``replay TASK SEED ACTIONS_NPY OUT RENDER``
    reset(seed) and apply the saved actions open loop. RENDER=1 renders two cameras every 4th step (the
    viewer/recorder path). Writes a digest of qpos, qvel and the observation after every control step.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
from _state_probe import EXPERTS, digest, env_state, make_env, obs_digest, strip_wall  # noqa: E402


def _expert(task: str):
    mod, _, attr = EXPERTS[task].partition(":")
    return getattr(importlib.import_module(mod), attr)()


def main(argv: list[str]) -> None:
    mode, task, seed = argv[0], argv[1], int(argv[2])
    env = make_env(task)
    try:
        obs, info = env.reset(seed=seed)
        out: dict = {
            "task": task,
            "seed": seed,
            "reset_state": env_state(env),
            "reset_obs": obs_digest(obs),
            "reset_events": strip_wall(info["events"]),
            "pid": os.getpid(),
        }
        if mode == "initial":
            Path(argv[3]).write_text(json.dumps(out, sort_keys=True))
            return
        if mode == "record":
            steps, actions_path, out_path = int(argv[3]), argv[4], argv[5]
            ctrl = _expert(task)
            ctrl.reset(env, obs)
            actions, events = [], []
            for _ in range(steps):
                a = ctrl.act(obs)
                a = env.hold_action() if a is None else np.asarray(a, dtype=float)
                actions.append(a)
                obs, _, _, _, step_info = env.step(a)
                events += step_info["events"]
            np.save(actions_path, np.array(actions))
            out["events"] = strip_wall(events)
            Path(out_path).write_text(json.dumps(out, sort_keys=True, default=str))
            return
        actions = np.load(argv[3])
        out_path, render = argv[4], argv[5] == "1"
        cams = list(env.scene.cameras)[:2]
        chain, events, frames = [], [], []
        for i, a in enumerate(actions):
            obs, _, _, _, step_info = env.step(a)
            events += step_info["events"]
            chain.append(digest(env.sim.data.qpos, env.sim.data.qvel) + obs_digest(obs))
            if render and i % 4 == 0:
                for c in cams:
                    frames.append(np.ascontiguousarray(env.render(c, 96, 72)))
        out.update(
            chain=chain,
            events=strip_wall(events),
            n_frames=len(frames),
            final_state=env_state(env),
        )
        np.savez(
            out_path + ".npz",
            qpos=env.sim.data.qpos.copy(),
            qvel=env.sim.data.qvel.copy(),
            frames=np.array(frames, dtype=np.uint8),
        )
        Path(out_path).write_text(json.dumps(out, sort_keys=True, default=str))
    finally:
        env.close()


if __name__ == "__main__":
    main(sys.argv[1:])
