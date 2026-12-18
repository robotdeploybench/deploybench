"""Record an expert cycle, inspect every physics substep and replay the actions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from deploybench.cli import check_robot_choice, verify_run
from deploybench.core.registry import _resolve, registered_tasks, spec
from deploybench.core.results import read_run
from deploybench.sim.registry import BACKENDS
from deploybench.tasks.common.demos import DemoRecorder, replay_demo
from deploybench.tasks.common.runner import level_config, make_controller


def _seating(env, rows):
    from deploybench.tasks.artichoke.dynamics import HEAD_CENTRE_FRAC, _quat_z_axis

    process = env.process
    emit = process.emit

    def record(event):
        emit(event)
        if event.get("result") != "loaded" and event["type"] != "processed":
            return
        snap = process.snapshot()
        members = [event["art"]] if event["type"] == "processed" else np.flatnonzero(snap.hole_of == event["hole"])
        for item in members:
            z = float(snap.local[item, 2] - env.cfg.geom.plate_top)
            cosine = float(np.clip(_quat_z_axis(snap.quat[item])[2], -1, 1))
            height = float(
                (process.bindings.length[item] - process.bindings.head_offset[item]) / (1 - HEAD_CENTRE_FRAC)
            )
            fraction = None if cosine <= 1e-8 else round(100 * (HEAD_CENTRE_FRAC - z / (height * cosine)), 2)
            rows.append(
                dict(
                    event=event["type"],
                    art=int(item),
                    t=event["t"],
                    hole=event["hole"],
                    tilt_deg=round(float(np.degrees(np.arccos(cosine))), 3),
                    head_centre_mm=round(1000 * z, 3),
                    inserted_pct=fraction,
                )
            )

    process.emit = record


class Audit(DemoRecorder):
    def __init__(self, inner, out, poses):
        super().__init__(inner, out)
        self.record_poses = poses
        self.poses = []
        self.result = {}
        self.count = Counter()
        self.depth = defaultdict(float)
        self.force = defaultdict(float)
        self.first = {}
        self.last = {}

    def reset(self, env, obs):
        import mujoco as mj

        super().reset(env, obs)
        sim = env.sim
        m, d = sim.model, sim.data
        names = [m.body(int(k)).name for k in m.geom_bodyid]
        is_robot = np.array([n.startswith("robot/") for n in names])
        joint_ids = [m.joint(name).id for name in env.robot_joints if m.joint(name).limited[0]]
        addr = m.jnt_qposadr[joint_ids]
        limits = m.jnt_range[joint_ids]
        span = limits[:, 1] - limits[:, 0]
        margins = np.full(len(joint_ids), np.inf)
        self.margins = margins
        self.joints = [m.joint(i).name for i in joint_ids]
        if hasattr(env.cfg, "artichoke"):
            _seating(env, self.result.setdefault("seats", []))
        self.result.update(dt=sim.dt, steps=0, backend=env.backend_name)
        step = sim.step
        wrench = np.empty(6)

        def inspect(n=1):
            for _ in range(n):
                step(1)
                self.result["steps"] += 1
                t = self.result["steps"] * sim.dt
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                    raise FloatingPointError(f"non-finite state at {t}")
                q = d.qpos[addr]
                np.minimum(margins, np.minimum(q - limits[:, 0], limits[:, 1] - q) / span, out=margins)
                if env.backend_name == "mujoco":
                    pairs = set()
                    for index, c in enumerate(d.contact):
                        a, b = c.geom
                        if c.exclude or not (is_robot[a] or is_robot[b]):
                            continue
                        key = tuple(sorted((names[a], names[b])))
                        pairs.add(key)
                        self.depth[key] = max(self.depth[key], -float(c.dist) * 1000)
                        mj.mj_contactForce(m, d, index, wrench)
                        self.force[key] = max(self.force[key], float(np.linalg.norm(wrench[:3])))
                else:
                    pairs = set()
                    for key, depth, force in sim.contact_metrics():
                        if any(name.startswith("robot/") for name in key):
                            pairs.add(key)
                            self.depth[key] = max(self.depth[key], depth * 1000)
                            self.force[key] = max(self.force[key], force)
                for key in pairs:
                    self.count[key] += 1
                    self.first.setdefault(key, t)
                    self.last[key] = t
                if self.record_poses and t + 1e-8 >= len(self.poses) * 0.1:
                    self.poses.append(np.r_[t, d.qpos, d.mocap_pos.ravel(), d.mocap_quat.ravel(), m.geom_group])

        sim.step = inspect

    def finish(self):
        self.save()
        if self.record_poses:
            np.savez_compressed(self.frame_dir / "poses.npz", a=self.poses)
        self.result["joint_margin_fraction"] = dict(zip(self.joints, self.margins.tolist(), strict=True))
        self.result["contacts"] = [
            dict(
                pair=k,
                first=round(self.first[k], 6),
                last=round(self.last[k], 6),
                count=self.count[k],
                depth_mm=round(self.depth[k], 4) if k in self.depth else None,
                peak_contact_n=round(self.force[k], 4) if k in self.force else None,
            )
            for k in sorted(self.count)
        ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=registered_tasks())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=BACKENDS, default="mujoco")
    parser.add_argument("--level")
    parser.add_argument("--robot")
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--poses", action="store_true")
    args = parser.parse_args(argv)
    task = spec(args.task)
    check_robot_choice(task.id, args.robot)
    view = _resolve(task.viewer)
    controller = "hold" if args.hold else view.level_experts.get(args.level, view.expert)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    audit = Audit(make_controller(controller), out, args.poses)
    cfg = level_config(task.id, args.level) if args.level else None
    _resolve(task.runner)(
        out, args.seconds, args.seed, controller=audit, backend=args.backend, robot=args.robot, task_cfg=cfg
    )
    audit.finish()
    manifest, events, summary = read_run(out)
    stats = audit.result
    if not verify_run(out)[0] or not np.isclose(stats["steps"] * stats["dt"], events[-1]["sim_s"]):
        raise ValueError("invalid source session or missed substeps")
    stats.update(
        task=task.id,
        seed=args.seed,
        robot=manifest["embodiment"],
        simtime=events[-1]["sim_s"],
        events=Counter(e["type"] for e in events),
    )
    report = replay_demo(out, out / "replay")
    stats["replay"] = {k: v for k, v in report.items() if k != "source"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(task.id, stats["steps"], summary["counts"], "exact replay", report["identical"])
    return int(not report["identical"] or not verify_run(out / "replay")[0])


if __name__ == "__main__":
    raise SystemExit(main())
