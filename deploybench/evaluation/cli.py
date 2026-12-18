"""CLI for the five-task YAM preview."""

import json
from pathlib import Path

DEFAULT_SETTINGS = Path("configs/benchmark.yaml")


def read_settings(path: Path) -> dict:
    """Reuse the experiment loader's safe YAML and duplicate-key checks."""
    from deploybench.evaluation.experiments import load

    if path.parent == Path("calibration") and not path.suffix:
        return calibration_settings(path.name)
    if path.suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("expected a YAML or JSON settings file")
    try:
        settings = load(path)
    except OSError:
        raise
    except Exception:
        # YAML parser errors can contain complete source lines.
        raise ValueError(f"invalid or duplicate settings in {path}") from None
    if not isinstance(settings, dict) or not isinstance(settings.get("models", {}), dict):
        raise ValueError("expected settings object and model mapping")
    if "checkpoint" in settings and "models" not in settings:
        raise ValueError("Use deploybench eval MODEL for a policy YAML")
    settings.pop("inference", None)
    settings.setdefault("profile", "preview")
    return settings


def calibration_settings(key):
    from deploybench.policies.open_track.snapshots import SNAPSHOTS

    if key not in SNAPSHOTS:
        raise ValueError(f"Unknown calibration model {key}")
    spec = SNAPSHOTS[key]
    name = spec.get("model_id", key)
    max_calls = 21000 if key == "groot" else 11000
    model = dict(
        transport="local", validated=False, hz=30, gpu_usd_hour=0, max_calls=max_calls, max_usd=1, reserve_usd=0.01
    )
    return dict(profile="preview", max_attempts=1, max_calls=max_calls, max_usd=1, models={name: model})


def parser(sub, *, include_options=True):
    p = sub.add_parser("evaluate", help="plan, execute or export the YAM cohort")
    if not include_options:
        return
    from .design import registry

    select = p.add_mutually_exclusive_group()
    select.add_argument("--model", choices=list(registry(include_local=True)), action="append")
    select.add_argument("--all", action="store_true", help="include all configured models")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print offline plan and blockers")
    mode.add_argument("--controls", action="store_true", help="run integrity probes and expert only")
    mode.add_argument("--live", action="store_true", help="run controls and models, may incur costs")
    mode.add_argument(
        "--report", type=Path, nargs="*", metavar="COHORT", help="rebuild preview reports offline from verified cohorts"
    )
    p.add_argument(
        "--carry-v8",
        type=Path,
        nargs="+",
        metavar="COHORT",
        help="import unchanged v8 tasks alongside replacement v9 loading runs",
    )
    p.add_argument("--reports-dir", type=Path, help="shared preview reports directory (default runs/reports)")
    mode.add_argument("--export", type=Path, metavar="RESULTS", help="export verified --out cohort to a new directory")
    p.add_argument(
        "--settings",
        type=Path,
        help=f"YAML or JSON profile and budgets. Dry runs default to {DEFAULT_SETTINGS}. "
        "Required for controls and live runs.",
    )
    p.add_argument(
        "--calibration",
        action="store_true",
        help="unranked YAM orders for Astra, Dream-1 and MolmoAct2 on seeds 8 and 9",
    )
    p.add_argument("--out", type=Path, help="cohort directory")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="parallel simulator workers for --controls only")


def evaluate(a):
    from .batch import run
    from .design import CALIBRATION_MODELS, design, registry
    from .export import export

    if a.workers < 1 or (not a.controls and a.workers != 1):
        raise ValueError("positive --workers for --controls only")
    if a.carry_v8 and a.report is None:
        raise ValueError("--carry-v8 requires --report")
    if a.reports_dir and not (a.live or a.report is not None):
        raise ValueError("--reports-dir requires --live or --report")
    reports = a.reports_dir or Path("runs/reports")
    if a.report is not None:
        from .report import publish

        if a.out or a.model or a.all or a.resume or a.settings or a.calibration:
            raise ValueError("--report takes raw cohort directories only")
        print(publish(a.report, reports, carry_v8=a.carry_v8 or ()))
        return 0
    if a.export:
        if not a.out or a.model or a.all or a.resume or a.settings or a.calibration:
            raise ValueError("use --out COHORT --export RESULTS only")
        export(a.out, a.export)
        return 0
    if not a.settings and not a.dry_run:
        raise ValueError("--controls and --live require an explicit --settings file")
    if not a.settings and not DEFAULT_SETTINGS.is_file():
        raise ValueError(f"missing {DEFAULT_SETTINGS}, run from the repository root or pass --settings")
    settings = read_settings(a.settings or DEFAULT_SETTINGS)
    if a.calibration:
        if settings["profile"] not in ("preview", "calibration"):
            raise ValueError("calibration requires YAM preview settings")
        settings["profile"] = "calibration"
    configured = settings.get("models")
    if configured is None:
        configured = registry() if a.all else {}
    elif a.model and not set(a.model).issubset(configured):
        raise ValueError("select only models listed in the settings file")
    names = a.model or list(configured)
    if settings["profile"] == "calibration" and not a.model and "calibration_case" not in settings:
        if not set(CALIBRATION_MODELS).issubset(configured):
            raise ValueError("missing calibration system, select a configured --model")
        names = list(CALIBRATION_MODELS)
    if not names:
        raise ValueError("select --model, --all or provide a nonempty models mapping")
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv(".env", override=False)
    plan = design(names, settings)
    if a.dry_run:
        if a.resume or a.out:
            raise ValueError("dry-run writes JSON to stdout only")
        print(json.dumps(plan, indent=2, allow_nan=False))
    else:
        if not a.out:
            raise ValueError("--out required")
        if a.reports_dir and plan["profile"] != "preview":
            raise ValueError("--reports-dir requires a scored preview")
        run(plan, a.out, resume=a.resume, controls_only=a.controls, workers=a.workers)
        if a.live and plan["profile"] == "preview":
            from .report import publish

            print(publish([a.out], reports))
    return 0
