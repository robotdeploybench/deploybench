"""Pre-action frames for the rigid YAM stations. No solver state or RGB is needed for replay."""

import json
from collections import defaultdict

import mujoco
import numpy as np

from deploybench.embodiments.bimanual import GripperOpenings


class Trajectory:
    def __init__(self, env):
        self.env = env
        self.grips = GripperOpenings(env)
        self.rows = defaultdict(list)

    def add(self, frame, obs, raw, action):
        sim = self.env.sim
        data = sim.data
        hidden = np.zeros(sim.model.nbody, dtype=bool)
        hidden[list(sim._hidden)] = True
        for name, value in dict(
            qpos=data.qpos,
            mocap_pos=data.mocap_pos,
            mocap_quat=data.mocap_quat,
            hidden=np.packbits(hidden),
            action=action,
            state=np.concatenate([obs["robot_qpos"], self.grips.read()]).astype(np.float32),
        ).items():
            self.rows[name].append(np.array(value, copy=True))
        for name, value in dict(obs, expert_action=raw, frame_index=frame).items():
            self.rows["obs/" + name].append(np.array(value, copy=True))

    def save(self, path, record, config):
        if len(self.rows["qpos"]) != record["frames"]:
            raise ValueError("Incomplete trajectory")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **self.rows, record=json.dumps(record, default=lambda x: x.tolist()), config=json.dumps(config))
        tmp.replace(path)


def load(path, seed, config):
    with np.load(path, allow_pickle=False) as f:
        record = json.loads(f["record"].item())
        if json.loads(f["config"].item()) != config or record["seed"] != seed:
            raise ValueError(f"Trajectory mismatch at {path}")
        arrays = {key: f[key] for key in f.files if key not in ("config", "record")}
    if any(len(v) != record["frames"] for v in arrays.values()):
        raise ValueError(f"Incomplete trajectory at {path}")
    return record, arrays


class Playback:
    def __init__(self, env):
        self.env = env
        self.model = env.sim.model
        self.data = env.sim.data
        self.groups = self.model.geom_group.copy()
        self.alpha = self.model.geom_rgba[:, 3].copy()

    def restore(self, rows, index):
        m, d = self.model, self.data
        d.qpos[:] = rows["qpos"][index]
        d.mocap_pos[:] = rows["mocap_pos"][index]
        d.mocap_quat[:] = rows["mocap_quat"][index]
        d.time = rows["obs/time"][index]
        hidden = np.unpackbits(rows["hidden"][index], count=m.nbody)[m.geom_bodyid].astype(bool)
        m.geom_group[:] = self.groups
        m.geom_rgba[:, 3] = self.alpha
        m.geom_group[hidden] = mujoco.mjNGROUP - 1
        m.geom_rgba[hidden, 3] = 0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        return hidden

    def render(self, rows, cameras):
        for i in range(len(rows["qpos"])):
            self.restore(rows, i)
            yield {key: self.env.render(camera, 320, 240) for key, camera in cameras.items()}
