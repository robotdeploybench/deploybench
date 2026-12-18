"""Download or audit the pinned YAM Open Track snapshots, without loading model code."""

import hashlib
import json
import os
from pathlib import Path

from .. import HUB


def manifest(section, name):
    return json.loads((Path(__file__).with_name("manifests") / f"{section}-{name}.json").read_text())


SNAPSHOTS = {name: {**spec, "files": manifest("open_track", name)} for name, spec in HUB["calibration"].items()}


def storage():
    return Path(os.getenv("DEPLOYBENCH_CHECKPOINTS", "~/.cache/deploybench/checkpoints")).expanduser()


def verify(directory, files):
    """Check Hub LFS SHA-256 and ordinary Git blob IDs against the packaged lock."""
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(files):
        raise ValueError(f"unexpected or missing snapshot files under {directory}: {sorted(actual ^ set(files))}")
    for name, (size, expected) in files.items():
        path = directory / name
        if path.stat().st_size != size:
            raise ValueError(f"incorrect size: {path}")
        digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"checksum mismatch: {path}")


def location(name):
    spec = SNAPSHOTS[name]
    return storage() / name / ("models--" + spec["checkpoint"].replace("/", "--")) / "snapshots" / spec["revision"]


def snapshot(name, *, download=False):
    spec = SNAPSHOTS[name]
    cache = storage() / name
    repo, revision = spec["checkpoint"], spec["revision"]
    if download:
        from huggingface_hub import snapshot_download

        snapshot_download(repo, revision=revision, cache_dir=cache, max_workers=5)
    directory = location(name)
    verify(directory, spec["files"])
    return directory


def parser(sub):
    p = sub.add_parser("open-track", aliases=["yam"], help="manage YAM Open Track weights and check local inference")
    actions = p.add_subparsers(dest="action", required=True)
    for action, help_text in (("download", "download and verify"), ("verify", "verify offline")):
        command = actions.add_parser(action, help=help_text)
        command.add_argument("model", choices=[*SNAPSHOTS, "all"])
    infer = actions.add_parser("infer", help="prepare weights and runtime, then run calibration inference")
    infer.add_argument("model", choices=list(SNAPSHOTS))
    setup = actions.add_parser("install", help="install an isolated local YAM worker with uv and Git")
    setup.add_argument("model", choices=["pi05", "groot", "lingbot", "g05"])
    assets = actions.add_parser("assets", help="download and verify additional local policy assets")
    assets.add_argument("model", choices=["pi05", "groot", "lingbot", "g05"])
    check = actions.add_parser("check", help="run ten unscored local YAM chunks on calibration seeds")
    check.add_argument("--settings", type=Path, help="custom preview settings, defaults to configs/yam5.yaml")
    check.add_argument("--model", help="local evaluation ID, e.g. molmoact2 or pi0.5")


def run(args):
    if args.action == "infer":
        os.environ.setdefault("MUJOCO_GL", "egl")
        from deploybench.evaluation.preflight import run_local_checks
        from deploybench.runtimes.open_track import install, runtime_root

        from .local import auxiliary

        if args.model != "molmoact2":
            install(args.model, runtime_root())
            auxiliary(args.model, download=True)
        snapshot(args.model, download=True)
        run_local_checks(Path(f"calibration/{args.model}"))
        return
    if args.action == "install":
        from deploybench.runtimes.open_track import install, runtime_root

        install(args.model, runtime_root())
        return
    if args.action == "assets":
        from .local import auxiliary

        for path in auxiliary(args.model, download=True).values():
            print(path)
        return
    if args.action == "check":
        from deploybench.evaluation.preflight import run_local_checks

        if args.settings is None:
            run_local_checks(Path("configs/yam5.yaml"), args.model or "molmoact2")
        else:
            run_local_checks(args.settings, args.model)
        return
    for name in SNAPSHOTS if args.model == "all" else [args.model]:
        directory = snapshot(name, download=args.action == "download")
        spec = SNAPSHOTS[name]
        print(
            json.dumps(
                dict(
                    checkpoint=spec["checkpoint"],
                    revision=spec["revision"],
                    path=str(directory),
                    files=len(spec["files"]),
                    bytes=sum(v[0] for v in spec["files"].values()),
                )
            ),
            flush=True,
        )
