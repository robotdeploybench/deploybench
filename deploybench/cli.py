"""Command-line interface: ``deploybench <command>``.

deploybench list                       registered task IDs
deploybench info <task-id>             task description, requirements, availability
deploybench card <task-id>             the task's evidence card (Markdown parameter table)
deploybench check <task-id>            evidence card vs code defaults (non-zero exit on mismatch)
deploybench fingerprint <task-id>      current vs recorded task fingerprint
deploybench run <task-id> [options]    one session or a batch of independent seeds
                                       (in-development tasks need --development)
deploybench verify <run-dir>           recompute the summary from the event log and compare
deploybench aggregate <run-dir>...     combine sessions (session = unit; Wilson + session bootstrap)
deploybench protocol <task-id>         the frozen evaluation protocol of a task version
deploybench versions                   simulator stack and pinned Menagerie commit
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from deploybench import __version__
from deploybench.registry import BACKENDS, ensure_available, missing_requirements, registered_tasks, spec


def check_robot_choice(task_id: str, robot: str | None) -> None:
    """Reject unsupported mounts before importing a simulator or creating a run."""
    from deploybench.embodiments.catalog import ids_for_task

    choices = ids_for_task(task_id)
    if robot is not None and robot not in choices:
        raise SystemExit(f"{task_id} does not support {robot!r}. Choose from {', '.join(choices)}.")


def _resolve(entry_point: str):
    module, _, attr = entry_point.partition(":")
    return getattr(importlib.import_module(module), attr)


def _card_module(task_id: str):
    s = spec(task_id)
    if not s.evidence:
        raise SystemExit(f"{task_id} has no evidence card")
    return importlib.import_module(s.evidence)


def _same(a: Any, b: Any, rtol: float = 1e-9) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], rtol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, rtol) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))
    return a == b


def verify_run(run_dir: str | Path, *, archive_fingerprints: Path | None = None) -> tuple[bool, list[str]]:
    """Re-derive a run's summary from its event log; report fingerprint and metric mismatches."""
    from deploybench.core.results import read_run

    return verify_loaded_run(*read_run(run_dir), archive_fingerprints=archive_fingerprints)


def verify_loaded_run(manifest, events, summary, *, archive_fingerprints: Path | None = None) -> tuple[bool, list[str]]:
    """Verify exactly the records the caller will use for aggregation or reporting."""
    from deploybench.fingerprint import fingerprint

    problems: list[str] = []
    task_id = manifest["task_id"]
    s = spec(task_id)
    if archive_fingerprints is None:
        if manifest["task_fingerprint"] != fingerprint(task_id):
            problems.append(f"task fingerprint differs from this installation's {task_id}")
    else:
        # Archived runs retain the hash of the original assets. Never use this
        # alternate reference for aggregation or new experiment validation.
        try:
            pinned = json.loads(archive_fingerprints.read_text())
        except (OSError, ValueError) as exc:
            return False, [f"cannot read archive fingerprints: {exc}"]
        if not isinstance(pinned, dict) or task_id not in pinned or manifest["task_fingerprint"] != pinned[task_id]:
            problems.append(f"task fingerprint differs from the archive's {task_id}")
    if summary is None:
        problems.append("summary.json missing")
        return False, problems
    for key in ("schema", "run_id", "task_id", "backend"):
        if summary.get(key) != manifest.get(key):
            problems.append(f"{key} differs between summary and manifest")
    if not s.summarizer:
        problems.append(f"{task_id} declares no summarizer")
        return False, problems
    if (
        not events
        or events[-1].get("type") != "session_end"
        or sum(e.get("type") == "session_end" for e in events) != 1
    ):
        return False, [*problems, "expected exactly one final session_end"]
    end = events[-1]
    cfg = manifest["protocol"].get("timing")
    timing = end.get("timing")
    if (cfg is None) != (timing is None):
        return False, [*problems, "timing record missing from manifest or event log"]
    if cfg is not None:
        from deploybench.core.timing import Timing, validate_clock

        try:
            schedule = Timing(**cfg)
            if schedule.mode != manifest["protocol"]["latency_mode"]:
                raise ValueError("latency mode differs from declared schedule")
            validate_clock(schedule, end)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            return False, [*problems, f"inconsistent operational clock: {error}"]
    elif manifest["protocol"].get("latency_mode", "paused_world") != "paused_world":
        return False, [*problems, "missing latency schedule"]
    recomputed = _resolve(s.summarizer)(events)
    for key, value in recomputed.items():
        if key not in summary or not _same(value, summary[key]):
            problems.append(f"{key} in summary.json differs from the event log")
    return not problems, problems


def _run_seed(seed: int, *, args: argparse.Namespace, runner: str, chosen: dict) -> Path:
    if args.policy:
        from deploybench.policy import Inputs, load_policy

        chosen = {
            **chosen,
            "controller": load_policy(
                args.policy,
                Inputs(
                    tuple(args.camera), state=args.state, normalized=args.normalized, control_mode=args.control_mode
                ),
            ),
        }
    out = args.out
    if args.seeds is not None:
        out = out / f"seed{seed:05d}"
        out.mkdir(parents=True, exist_ok=False)
    return Path(
        _resolve(runner)(
            out_dir=out,
            seconds=args.seconds,
            seed=seed,
            viewer=args.viewer,
            backend=args.backend,
            realtime=args.realtime,
            video_camera=args.video_camera,
            trace=args.trace,
            **chosen,
        )
    )


def _run_sessions(args: argparse.Namespace, runner: str, chosen: dict):
    from functools import partial

    run = partial(_run_seed, args=args, runner=runner, chosen=chosen)
    seeds = args.seeds or [args.seed if args.seed is not None else 0]
    if args.seeds:
        for seed in seeds:
            dest = args.out / f"seed{seed:05d}"
            if dest.exists():
                raise SystemExit(f"batch output already exists: {dest}")
    if args.workers == 1 or len(seeds) == 1:
        yield from map(run, seeds)
        return

    # Resolve the runner in each child. Never fork a live simulator, GL or CUDA context.
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds)), mp_context=get_context("spawn")) as pool:
        yield from pool.map(run, seeds)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="deploybench", description="DeployBench command-line interface")
    ap.add_argument("--version", action="version", version=f"deploybench {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list registered task IDs")
    for name, hlp in (
        ("info", "describe a task"),
        ("card", "print the evidence card"),
        ("check", "check the evidence card against the code defaults"),
        ("fingerprint", "current vs recorded task fingerprint"),
    ):
        sub.add_parser(name, help=hlp).add_argument("task_id")
    run = sub.add_parser("run", help="run sessions (hold controller by default)")
    run.add_argument("task_id")
    run.add_argument("--out", type=Path, required=True, help="run directory to create")
    run.add_argument("--seconds", type=float, default=60.0, help="simulated machine time")
    seeds = run.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="single session seed (default 0)")
    seeds.add_argument("--seeds", type=int, nargs="+", help="independent sessions under OUT/seedNNNNN")
    run.add_argument("--workers", type=int, default=1, help="maximum concurrent processes for --seeds")
    run.add_argument("--level", default=None, help="a level of the task's protocol, e.g. L1 (default: the task's)")
    run.add_argument("--backend", choices=BACKENDS, default="mujoco", help="physics solver")
    run.add_argument("--robot", help="robot card (see deploybench info <task-id> for compatible mounts)")
    run.add_argument(
        "--controller",
        default=None,
        help="hold (default), random, expert, expert_video (BoxFolding with ALOHA only) "
        "or module:callable returning a controller",
    )
    run.add_argument(
        "--development",
        action="store_true",
        help="allow an in-development task (the run is not a published reference result)",
    )
    from deploybench.core import MODES

    run.add_argument("--policy", help="module:factory returning a policy with detached inputs")
    run.add_argument("--camera", action="append", default=[], help="RGB camera for --policy (repeatable)")
    run.add_argument("--state", action="store_true", help="declare privileged object state for --policy")
    run.add_argument("--control-mode", choices=("joint_pos", "eef_delta_pose", "eef_abs_pose"), default="eef_abs_pose")
    run.add_argument("--normalized", action="store_true", help="normalized arm-only policy actions")
    run.add_argument("--latency", choices=MODES)
    run.add_argument("--delay-ms", type=float, help="override measured inference delay for controlled experiments")
    run.add_argument("--period-ticks", type=int, default=1)
    run.add_argument("--max-age-ticks", type=int)
    run.add_argument("--async-inference", action="store_true")
    run.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    run.add_argument("--realtime", action="store_true", help="pace the session to the wall clock")
    run.add_argument("--video-camera", default=None, help="record video.mp4 from this scene camera")
    run.add_argument("--trace", action="store_true", help="print the machine state every simulated second")
    dream1 = sub.add_parser("dream1", help="run Dream-1 inference on a simulated bimanual robot")
    molmo = sub.add_parser("molmoact2", help="run local MolmoAct2 inference on simulated bimanual YAM")
    pi05 = sub.add_parser("pi05", help="run local OpenPI pi05_base inference on simulated bimanual YAM")
    pi05.add_argument(
        "--openpi-python",
        default=os.getenv("OPENPI_PYTHON", "../frameworks/openpi/.venv/bin/python"),
        help="Python executable from the OpenPI checkout (or set OPENPI_PYTHON)",
    )
    from deploybench.policies import CHECKPOINTS
    from deploybench.policies.groot import CHECKPOINT

    groot = sub.add_parser("groot", help="run NVIDIA GR00T N1.7 on simulated bimanual YAM")
    groot.add_argument(
        "--groot-python",
        default=os.getenv("GROOT_PYTHON", "../frameworks/Isaac-GR00T/.venv/bin/python"),
        help="Isaac-GR00T Python executable (or set GROOT_PYTHON)",
    )
    groot.add_argument(
        "--checkpoint", default=CHECKPOINT, help=f"XDOF checkpoint directory or Hub ID (default: {CHECKPOINT})"
    )
    groot.add_argument("--revision", help="Hub commit or tag (pinned by default for the NVIDIA base checkpoint)")
    groot.add_argument("--offline", action="store_true", help="load GR00T and Cosmos from local files only")
    from deploybench.policies.praxis import REVISION

    praxis = sub.add_parser("praxis", help="run Runway Praxis-1 YAM NVFP4 on simulated bimanual YAM")
    praxis.add_argument("--praxis-python", default=os.getenv("PRAXIS_PYTHON", "auto"))
    praxis.add_argument("--revision", default=REVISION, help="Hub revision of runwayml/praxis-1-yam-nvfp4")
    praxis.add_argument("--offline", action="store_true", help="use cached Praxis, Wan and Qwen weights only")
    lingbot = sub.add_parser("lingbot", help="run RobbyAnt LingBot-VLA v2 6B on simulated bimanual YAM")
    lingbot.add_argument("--lingbot-python", default=os.getenv("LINGBOT_PYTHON", "auto"))
    lingbot.add_argument(
        "--lingbot-root",
        default=os.getenv("LINGBOT_ROOT", "auto"),
        help="upstream LingBot checkout",
    )
    lingbot.add_argument("--revision", default=CHECKPOINTS["lingbot"]["revision"])
    lingbot.add_argument("--offline", action="store_true", help="use cached weights and YAM configuration only")
    local_policies = (molmo, pi05, groot, praxis, lingbot)
    for policy in (dream1, *local_policies):
        policy.add_argument("--task", default="BoxPacking-v0")
        policy.add_argument("--seconds", type=float, help="simulation duration (default: until stopped)")
        policy.add_argument("--seed", type=int, default=0)
        policy.add_argument("--out", type=Path, required=True)
        policy.add_argument("--backend", choices=("mujoco", "steel"), default="mujoco")
        policy.add_argument(
            "--nvidia", action=argparse.BooleanOptionalAction, help="NVIDIA PRIME (auto-detect by default)"
        )
        policy.add_argument("--viewer", action="store_true")
        policy.add_argument(
            "--camera-preview", action="store_true", help="show left wrist, top and right wrist in a separate window"
        )
        recording = policy.add_mutually_exclusive_group()
        recording.add_argument("--video-camera", help="record a named scene camera directly in --out")
        recording.add_argument(
            "--save-video",
            nargs="?",
            const="top",
            choices=("top", "all"),
            help="save each episode under --out with top video (default) or all three camera views",
        )
        policy.add_argument("--episodes", type=int, default=1, help="number of episodes with consecutive seeds")
    for policy in local_policies:
        policy.add_argument("--robot", choices=["i2rt_yam_bimanual"], default="i2rt_yam_bimanual")
        policy.add_argument("--prompt", required=True)
        policy.add_argument("--device", default="cuda:0", help="CUDA device for inference")
        limit = {groot: 27, praxis: 28}.get(policy, 20)
        policy.set_defaults(max_horizon=limit)
        policy.add_argument(
            "--horizon", type=int, default=10, help=f"20 Hz ticks before replanning (1-{limit}, default 10)"
        )
    dream1.add_argument("--robot", help="compatible robot card (default: task reference)")
    dream1.add_argument("--checkpoint", default=CHECKPOINTS["dream1"]["checkpoint"])
    source = dream1.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--live-robot-id", help="Dedicated simulation station ID for Dream Live View")
    demos = sub.add_parser("demos", help="validate experts, collect demonstrations or verify datasets")
    sweep = sub.add_parser("eval", help="evaluate policies across all native YAM tasks")
    policy_names = tuple(name for name, parser in sub.choices.items() if parser in (*local_policies, dream1))
    sweep.add_argument("policies", nargs="+", choices=policy_names)
    sweep.add_argument("--settings", type=Path, default=Path("configs/benchmark.yaml"))
    sweep.add_argument("--dry-run", action="store_true", help="show the plan without loading models or writing files")
    verify = sub.add_parser("verify", help="recompute a run's summary from its event log")
    verify.add_argument("run_dir", type=Path)
    verify.add_argument("--archive-fingerprints", type=Path, help="check against a pinned historical task map")
    sub.add_parser("aggregate", help="combine verified sessions").add_argument("run_dirs", type=Path, nargs="+")
    sub.add_parser("protocol", help="print the frozen evaluation protocol").add_argument("task_id")
    sub.add_parser("versions", help="simulator stack and pinned Menagerie commit")
    assets = sub.add_parser("assets", help="locate, verify or export the portable asset library")
    asset_action = assets.add_mutually_exclusive_group()
    asset_action.add_argument("--check", action="store_true", help="verify all files against the SHA-256 manifest")
    asset_action.add_argument("--export", type=Path, metavar="DIRECTORY", help="copy assets to a new directory")
    from deploybench.evaluation.cli import parser as evaluation_parser
    from deploybench.policies import yam_snapshots

    yam_snapshots.parser(sub)
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "demos":
        from deploybench.demonstrations import cli as demo_cli

        demo_cli.add_arguments(demos)
    evaluation_parser(sub, include_options="evaluate" in argv)
    a = ap.parse_args(argv)
    if a.cmd == "demos":
        demo_cli.execute(a, demos)
        return 0
    if a.cmd == "yam":
        try:
            yam_snapshots.run(a)
            return 0
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            ap.error(str(exc))
    if a.cmd == "eval":
        from deploybench.evaluation.inference import evaluate_policies

        try:
            return evaluate_policies(a, sub.choices)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            ap.error(str(exc))
        except KeyboardInterrupt:
            return 130
    if a.cmd == "evaluate":
        from deploybench.evaluation.cli import evaluate

        try:
            return evaluate(a)
        except (ValueError, RuntimeError, OSError) as error:
            ap.error(str(error))

    if a.cmd in policy_names:
        from deploybench.embodiments.catalog import ids_for_task

        if a.task not in registered_tasks():
            ap.error(f"unknown task {a.task!r}")
        check_robot_choice(a.task, a.robot)
        a.robot = a.robot or ids_for_task(a.task)[0]
        if a.seconds is not None and (not math.isfinite(a.seconds) or a.seconds <= 0):
            ap.error("--seconds must be finite and positive")
        if a.episodes < 1:
            ap.error("--episodes must be positive")
        if a.episodes > 1 and a.seconds is None:
            ap.error("provide --seconds per episode when running multiple episodes")
        if (a.save_video or a.cmd in ("groot", "praxis", "lingbot")) and not (a.viewer or a.camera_preview):
            os.environ.setdefault("MUJOCO_GL", "egl")
            a.nvidia = False
        if a.cmd != "dream1":
            if not a.prompt.strip():
                ap.error("provide a nonempty prompt")
            if not 1 <= a.horizon <= a.max_horizon:
                ap.error(f"--horizon must be between 1 and {a.max_horizon}")
            if a.cmd == "groot":
                if not a.checkpoint.strip() or (a.revision is not None and not a.revision.strip()):
                    ap.error("provide a nonempty checkpoint and revision")
                if a.revision and Path(a.checkpoint).is_dir():
                    ap.error("--revision requires a Hub checkpoint ID")
            if a.cmd != "molmoact2":
                if a.cmd in ("praxis", "lingbot") and not a.revision.strip():
                    ap.error("provide a nonempty revision")
                run_local = _resolve(f"deploybench.policies.{a.cmd}.runner:run_{a.cmd}")
                if not a.device.startswith("cuda:") or not a.device[5:].isdecimal():
                    ap.error("use --device cuda:N")
                try:
                    run_local(a)
                except (OSError, RuntimeError) as exc:
                    ap.error(str(exc))
                return 0
            try:
                from deploybench.policies.molmoact2.runner import run_molmoact2
            except ModuleNotFoundError as exc:
                ap.error(f"Missing {exc.name}. Install with uv sync --locked --extra molmoact2")
            run_molmoact2(a)
            return 0
        if a.live_robot_id and a.robot != "i2rt_yam_bimanual":
            ap.error("Dream Live View requires YAM")
        if not (a.prompt or a.live_robot_id or "").strip():
            ap.error("provide a nonempty prompt or Live View station ID")
        try:
            from deploybench.policies.dream1.runner import run_dream1
        except ModuleNotFoundError as exc:
            ap.error(f"Missing {exc.name}. Install with uv sync --locked --extra mujoco --extra dream")
        run_dream1(a)
        return 0

    if a.cmd == "assets":
        from deploybench.models.library import ASSET_ROOT, check_assets, export_assets

        if a.check:
            problems = check_assets()
            print("NOT verified:\n  " + "\n  ".join(problems) if problems else "verified: asset checksums match")
            return 1 if problems else 0
        if a.export is not None:
            try:
                print(export_assets(a.export))
            except (ValueError, OSError) as error:
                raise SystemExit(str(error)) from error
        else:
            print(ASSET_ROOT)
        return 0
    if a.cmd == "list":
        for t in registered_tasks():
            print(t)
        return 0
    if a.cmd == "info":
        from deploybench.embodiments.catalog import ids_for_task

        s = spec(a.task_id)
        missing = missing_requirements(s)
        print(f"{s.id}\n  {s.description}\n  entry point: {s.entry_point}")
        print(f"  requires: {', '.join(s.requires) or '-'}  (extra: {s.extra or '-'})")
        note = " (Steel requires the steel extra and CUDA)" if "steel" in s.backends else ""
        print(f"  physics choices: {', '.join(s.backends)}{note}")
        robots = ids_for_task(s.id)
        print(f"  robots (reference first): {', '.join(robots)}")
        print(f"  status: {s.status}")
        print("  requirements: met" if not missing else f"  requirements: missing {', '.join(missing)}")
        return 0
    if a.cmd == "card":
        print(_card_module(a.task_id).markdown())
        return 0
    if a.cmd == "check":
        return 1 if _card_module(a.task_id).check() else 0
    if a.cmd == "fingerprint":
        from deploybench.fingerprint import fingerprint, recorded_fingerprints

        cur, rec = fingerprint(a.task_id), recorded_fingerprints().get(a.task_id)
        print(f"current  {cur}\nrecorded {rec}")
        return 0 if cur == rec else 1
    if a.cmd == "run":
        s = spec(a.task_id)
        check_robot_choice(s.id, a.robot)
        try:
            ensure_available(s, a.development)
        except NotImplementedError as error:
            raise SystemExit(str(error)) from error
        if a.backend not in s.backends:
            raise SystemExit(f"{s.id} does not support {a.backend}. Choose from {', '.join(s.backends)}.")
        if not s.runner:
            raise SystemExit(f"{a.task_id} has no scripted-reference runner")
        # robot/controller only when given, so each runner keeps its own defaults
        chosen = {k: v for k, v in (("robot", a.robot), ("controller", a.controller)) if v is not None}
        if a.policy and a.controller:
            ap.error("choose --policy or --controller")
        if not a.policy and (
            a.control_mode != "eef_abs_pose" or a.state or a.normalized or a.camera or a.async_inference
        ):
            ap.error("policy inputs and asynchronous inference require --policy")
        if a.policy or a.latency or a.delay_ms is not None or a.period_ticks != 1 or a.max_age_ticks is not None:
            try:
                from deploybench.core.timing import Timing

                chosen["timing"] = Timing(
                    a.latency or "paused_world", a.delay_ms, a.period_ticks, a.max_age_ticks, a.async_inference
                )
            except ValueError as exc:
                ap.error(str(exc))
        if a.controller == "expert":
            view = _resolve(s.viewer)
            chosen["controller"] = view.level_experts.get(a.level, view.expert)
        if a.level is not None:
            from deploybench.tasks._runner import level_config

            try:
                chosen["task_cfg"] = level_config(a.task_id, a.level)
            except ValueError as error:
                raise SystemExit(str(error)) from error
        if a.workers < 1 or (a.seeds is None and a.workers != 1):
            ap.error("use --seeds with a positive --workers count for batch runs")
        if a.seeds is not None:
            if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
                ap.error("--seeds requires distinct nonnegative seeds")
            if a.viewer:
                ap.error("--viewer requires a single run with --seed")
        for run_dir in _run_sessions(a, s.runner, chosen):
            summary = json.loads((run_dir / "summary.json").read_text())
            line = getattr(importlib.import_module(s.runner.partition(":")[0]), "summary_line", None)
            print(line(summary) if line else json.dumps(summary["metrics"], indent=1))
            print(f"run directory: {run_dir}")
        return 0
    if a.cmd == "verify":
        ok, problems = verify_run(a.run_dir, archive_fingerprints=a.archive_fingerprints)
        if a.archive_fingerprints:
            print(f"Historical verification against {a.archive_fingerprints}")
        print("verified: summary matches the event log" if ok else "NOT verified:\n  " + "\n  ".join(problems))
        return 0 if ok else 1
    if a.cmd == "aggregate":
        from deploybench.core.results import read_run
        from deploybench.metrics import aggregate_sessions

        reference = None
        summaries = []
        for d in a.run_dirs:
            manifest, events, summary = read_run(d)
            ok, problems = verify_loaded_run(manifest, events, summary)
            if not ok:
                raise SystemExit(f"{d} does not verify: {problems}")
            if reference is None:
                reference = manifest
            for k in ("latency_mode", "seconds", "timing"):
                if manifest["protocol"].get(k) != reference["protocol"].get(k):
                    raise SystemExit(f"{d}: cannot pool sessions with different {k}")
            for key in ("task_id", "embodiment", "config", "controller"):
                if manifest.get(key) != reference.get(key):
                    raise SystemExit(f"{d}: cannot pool sessions with different {key}")
            summaries.append({**summary, "backend": manifest.get("backend")})
        try:
            print(json.dumps(aggregate_sessions(summaries), indent=1, allow_nan=False))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return 0
    if a.cmd == "protocol":
        s = spec(a.task_id)
        if not s.protocol:
            raise SystemExit(f"{a.task_id} has no frozen protocol")
        print(json.dumps(_resolve(s.protocol), indent=1))
        return 0
    if a.cmd == "versions":
        from deploybench.core.provenance import package_versions
        from deploybench.sim.interface import MENAGERIE_COMMIT

        for dist, ver in package_versions().items():
            print(f"{dist:15s} {ver or '-'}")
        print(f"{'menagerie':15s} {MENAGERIE_COMMIT}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
