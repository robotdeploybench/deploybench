"""Record sessions with verified identity, actions, timing and cost evidence."""

import hashlib
import tempfile
from contextlib import ExitStack

import numpy as np

from deploybench.core.fingerprint import digest
from deploybench.core.registry import _resolve, spec
from deploybench.core.results import read_run
from deploybench.core.timing import Timing
from deploybench.evaluation import experiments as exp
from deploybench.evaluation.cohort import production
from deploybench.policies import InvalidCommand
from deploybench.tasks.common.demos import DemoRecorder
from deploybench.tasks.common.runner import make_controller

from . import adapters
from .design import ORDER_PROFILES
from .meter import charges
from .protocol import OrderMonitor, outcome
from .scene import scene_hash


def identity(plan, job):
    model = plan["models"].get(job["model"])
    config = dict(design=digest(plan), job=job, control_mode=model["control_mode"] if model else "eef_abs_pose")
    if plan.get("profile") in ORDER_PROFILES:
        config["order_rules"] = plan["rules"]
    return config


class Tracked:
    def __init__(self, inner, plan, job, expected_scene=None):
        self.inner = inner
        self.name = job["model"]
        self.config = identity(plan, job)
        self.kind = "scripted" if self.name == "expert" else "learned"
        self.weights = plan["models"].get(self.name, {}).get("checkpoint")
        self.saturated = self.holds = self.remaining = 0
        self.invalid = []
        self.expected_scene = expected_scene
        self.monitor = None
        if "order_rules" in self.config:
            task = job["task"]
            self.monitor = OrderMonitor(task, plan["rules"], plan["tasks"][task]["seconds"])
        row = plan["models"].get(self.name, {})
        self.chunk = row.get("options", {}).get("chunk_ticks", row.get("chunk_ticks", 1))

    def reset(self, env, obs):
        self.env = env
        if self.monitor:
            from .orders import check_stock

            check_stock(self.monitor.task, env)
            self.scene_hash = scene_hash(env)
            if self.expected_scene is not None and self.scene_hash != self.expected_scene:
                raise ValueError("initial scene differs across systems")
        self.inner.reset(env, obs)
        if env.control_mode != self.config["control_mode"]:
            raise ValueError("action interface mismatch")

    def act(self, obs):
        if self.remaining:
            self.remaining -= 1
            return None
        try:
            action = self.inner.act(obs)
        except InvalidCommand:
            if self.name == "expert":
                raise
            self.invalid.append(dict(tick=self.monitor.steps if self.monitor else None, reason="invalid_chunk"))
            self.holds += 1
            self.remaining = self.chunk - 1
            return None
        if action is None:
            return None
        a = np.asarray(action, dtype=float)
        env = self.env
        if a.shape != (env.action_dim,) or not np.isfinite(a).all():
            raise ValueError("invalid action")
        if env.control_mode == "joint_pos":
            q = a.reshape(2, 7)[:, :6].flatten()
            self.saturated += int(not np.allclose(q, env.ik.limit_targets(env._q_cmd, q)))
        return a

    def stats(self):
        stats = {"joint_target_clipped_ticks": self.saturated if self.config["control_mode"] == "joint_pos" else None}
        if hasattr(self.inner, "agent"):
            stats.update(self.inner.agent.stats())
        elif self.name != "expert":
            stats.update(fallback_holds=self.holds, invalid_commands=self.invalid)
            if isinstance(getattr(self.inner, "stats", None), dict):
                stats["policy"] = dict(self.inner.stats)
        if self.monitor:
            stats.update(order=self.monitor.result(), scene_hash=self.scene_hash)
        return stats


def check_recording(folder):
    """Decode every frame and replay without a policy before admitting an order."""
    import imageio_ffmpeg

    from deploybench.tasks.common.demos import replay_demo
    from deploybench.tasks.common.runner import VIDEO_FPS

    _, events, _ = read_run(folder)
    frames = imageio_ffmpeg.read_frames(str(folder / "video.mp4"))
    metadata = next(frames)
    if metadata["size"] != (960, 240) or metadata["fps"] != VIDEO_FPS:
        raise ValueError("wrong order video layout")
    total = 0
    for frame in frames:
        views = np.frombuffer(frame, dtype=np.uint8).reshape(240, 3, 320, 3)
        if (np.ptp(views, axis=(0, 2, 3)) == 0).any() or any(
            np.array_equal(views[:, i], views[:, j]) for i, j in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError("empty or duplicate camera")
        total += 1
    if total != (events[-1]["steps"] + 1) // 2:
        raise ValueError("incomplete recording")
    with tempfile.TemporaryDirectory(dir=folder) as replay:
        report = replay_demo(folder, replay)
    if not report["identical"] or not report["exact_actions"] or not report["order_equal"]:
        raise ValueError("recorded actions did not reproduce the order")
    return dict(frames=total, replay_identical=True)


def _record_decisions(plan, job):
    enabled = plan.get("profile") == "preview" or "calibration_case" in plan["settings"]
    return enabled and plan["models"].get(job["model"], {}).get("adapter") in {"responses", "anthropic"}


def episode(plan, job, folder, budget, client=None, *, expected_scene=None):
    task = job["task"]
    name = job["model"]
    with ExitStack() as stack:
        ordered = plan.get("profile") in ORDER_PROFILES
        opts = {}
        camera = plan["cameras"]["overhead"]
        if ordered:
            from .orders import preview_config, preview_expert

            opts.update(task_cfg=preview_config(task, plan["tasks"][task]["seconds"]))
            camera = tuple(plan["cameras"].values())
        if name == "expert":
            inner = (
                preview_expert(task)
                if ordered
                else make_controller(exp._controller(spec(task), {"controller": "expert"}))
            )
        else:
            model_opts = (
                dict(instruction=plan["agent"]["goals"][task], timeout_s=plan["rules"]["timeout_s"]) if ordered else {}
            )
            if plan["models"][name]["adapter"] == "praxis":
                model_opts["seed"] = job["seed"]
            inner = adapters.build(
                task, plan["models"][name], budget.meter(name, folder / "calls.jsonl"), stack, client, **model_opts
            )
            if _record_decisions(plan, job):
                inner.decision_dir = folder / "decisions"
        ctrl = Tracked(inner, plan, job, expected_scene)
        recorder = DemoRecorder(ctrl, folder)
        _resolve(spec(task).runner)(
            folder,
            seconds=plan["tasks"][task]["seconds"],
            seed=job["seed"],
            robot=plan["robot"],
            backend=plan["tasks"][task].get("backend", "mujoco"),
            timing=Timing(),
            controller=recorder,
            video_camera=camera,
            after_step=ctrl.monitor,
            **opts,
        )
        demo = recorder.save()
        with np.load(demo) as data:
            np.savez_compressed(folder / "actions.npz", **{k: data[k] for k in ("action", "action_held", "time")})
        exp._atomic(folder / "telemetry.json", dict(**ctrl.stats(), calls=charges(folder / "calls.jsonl")))
    if ordered:
        exp._atomic(folder / "recording.json", check_recording(folder))


def attempt_errors(folders):
    errors = []
    for folder in folders:
        path = folder / "failure.json"
        if path.exists():
            errors.append(exp.load(path)["error"])
        elif not (folder / "summary.json").exists():
            errors.append("Interrupted")
    return errors


def receipt(plan, job, folder):
    condition = plan["tasks"][job["task"]]
    m, events, _ = exp.checked_run(folder, condition, job["seed"])
    return _receipt(plan, job, folder, m, events)


def _receipt(plan, job, folder, m, events):
    condition = plan["tasks"][job["task"]]
    if (
        m["controller"]["name"] != job["model"]
        or m["controller"]["config"] != identity(plan, job)
        or m["controller"]["weights"] != plan["models"].get(job["model"], {}).get("checkpoint")
        or any(m["software"].get(k) != v for k, v in plan["assets"].items())
    ):
        raise ValueError("session does not match pinned design")
    if "order" in condition:
        outcome(condition, events[-1])
    telemetry = exp.load(folder / "telemetry.json")
    calls = charges(folder / "calls.jsonl")
    if telemetry != {**events[-1]["controller_stats"], "calls": calls} or (job["model"] != "expert" and not calls):
        raise ValueError("missing or modified call log")
    if (folder / "failure.json").exists() or not (folder / "video.mp4").stat().st_size:
        raise ValueError("failed session or missing video")
    with np.load(folder / "actions.npz") as data, np.load(folder / "demo.npz") as demo:
        if len(data["action"]) != events[-1]["steps"] or any(
            not np.array_equal(data[k], demo[k]) for k in ("action", "action_held", "time")
        ):
            raise ValueError("invalid action trace")
    hashes = exp.checksums(folder)
    files = ["video.mp4", "demo.npz", "actions.npz", "telemetry.json", "calls.jsonl"]
    if _record_decisions(plan, job):
        ticks = range(0, events[-1]["steps"], plan["agent"]["chunk_steps"])
        if telemetry["model_calls"] != len(ticks):
            raise ValueError("unexpected decision count")
        for tick in ticks:
            prefix = f"decisions/{tick:06d}"
            turn = f"{prefix}/turn.json"
            if exp.load(folder / turn)["step"] != tick:
                raise ValueError("misaligned decision evidence")
            files.append(turn)
            files.extend(f"{prefix}/{camera}.png" for camera in plan["cameras"])
    if "order" in condition:
        files.append("recording.json")
        if exp.load(folder / "recording.json") != dict(frames=(events[-1]["steps"] + 1) // 2, replay_identical=True):
            raise ValueError("invalid recording evidence")
    for file in files:
        if file == "calls.jsonl" and not calls:
            continue
        with (folder / file).open("rb") as stream:
            hashes[file] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(run_id=m["run_id"], attempt=folder.name, hashes=hashes, **job)


def verify_attempts(plan, root, job, budget, *, recover=False):
    parent = root / job["model"] / job["task"] / f"seed_{job['seed']:03d}"
    folders = exp.attempts(parent, "development")
    saved = parent / "result.json"
    if not folders:
        if saved.exists():
            raise ValueError("missing attempts")
        return parent, folders, None
    calls = []
    for folder in folders:
        rows = charges(folder / "calls.jsonl")
        budget.add(job["model"], rows)
        calls.extend(rows)
    last = folders[-1]
    if len(folders) > plan["settings"].get("max_attempts", 3):
        raise ValueError("too many attempts")
    # Recording verification is the final atomic step. A hard interruption
    # after simulation but before that marker cannot count as a finished order.
    if plan.get("profile") in ORDER_PROFILES and not (last / "recording.json").exists():
        if saved.exists():
            raise ValueError("missing recording evidence")
        summary_file = last / "summary.json"
        if summary_file.exists() and recover:
            if not (last / "failure.json").exists():
                exp._atomic(last / "failure.json", {"error": "InterruptedRecording"})
            summary_file.rename(last / "invalid-summary.json")
        return parent, folders, None
    if not (last / "summary.json").exists():
        if saved.exists():
            raise ValueError("missing completed session")
        return parent, folders, None
    condition = plan["tasks"][job["task"]]
    m, events, summary = exp.checked_run(last, condition, job["seed"])
    record = _receipt(plan, job, last, m, events)
    errors = attempt_errors(folders)
    record["history"] = digest([calls, errors])
    if saved.exists():
        if exp.load(saved) != record:
            raise ValueError("modified session receipt")
    elif recover:
        exp._atomic(saved, record)
    else:
        raise ValueError("missing session receipt")
    metrics = production(summary)
    if "order" in condition:
        # Keep native intervention diagnostics, not native rates or warm-up windows.
        metrics = {k: v for k, v in metrics.items() if k.startswith("assist")}
        metrics.update(outcome(condition, events[-1]))
        metrics.update(
            session_assists_per_hour=3600 * metrics["assists"] / metrics["actual_s"],
            scene_hash=events[-1]["controller_stats"]["scene_hash"],
        )
    return (
        parent,
        folders,
        dict(
            **job,
            run_id=record["run_id"],
            **metrics,
            calls=calls,
            attempts=len(folders),
            attempt_errors=errors,
            telemetry=events[-1]["controller_stats"],
            wall_s=events[-1]["wall_s"],
            operational_s=summary["timing"]["operational_s"],
            evidence=digest(record),
        ),
    )
