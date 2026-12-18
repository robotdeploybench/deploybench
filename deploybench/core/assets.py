"""Locate, verify and export the packaged asset library without importing a simulator.

Default assets are read directly from the installed package. Non-default procedural
variants are built once in a content-addressed cache; the package is never written
at runtime. A manifest versions and checksums the portable files.
"""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from deploybench.core.paths import cache_dir

_TASKS = Path(__file__).resolve().parents[1] / "tasks"
_PACKAGED = _TASKS / "common/assets/data"
ASSET_ROOT = _PACKAGED
ASSET_VERSION = "deploybench.assets/1"


def _providers(root: Path) -> tuple[Path, ...]:
    if root != _PACKAGED:
        return (root,)  # An exported or freshly generated library.
    return tuple(sorted(_TASKS.glob("*/assets/data")))


def _owners(providers: tuple[Path, ...]) -> dict[tuple[str, ...], Path]:
    """One provider per logical version directory, e.g. objects/product_box/v0."""
    owners = {}
    for provider in providers:
        for directory in provider.glob("*/*/*"):
            if directory.is_dir():
                key = directory.relative_to(provider).parts
                if key in owners:
                    raise ValueError(f"duplicate asset directory {'/'.join(key)} in {provider} and {owners[key]}")
                owners[key] = provider
    return owners


@functools.lru_cache(maxsize=1)
def _packaged_owners() -> dict[tuple[str, ...], Path]:
    return _owners(_providers(_PACKAGED))


def asset_files(root: Path | None = None) -> dict[str, Path]:
    """Map portable names to physical files, including files missing from the manifest."""
    providers = _providers(ASSET_ROOT if root is None else root)
    _owners(providers)
    files = {}
    for provider in providers:
        for path in provider.rglob("*"):
            if path.is_file():
                name = path.relative_to(provider).as_posix()
                if name in files:
                    raise ValueError(f"duplicate asset file {name}")
                files[name] = path
    return files


def _relative(relative: str) -> PurePosixPath:
    path = PurePosixPath(relative)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError(f"asset reference must be relative to the library: {relative!r}")
    return path


def asset_path(relative: str, *, root: Path | None = None) -> Path:
    """Resolve a portable model-library reference without leaving the asset root."""
    path = _relative(relative)
    root = ASSET_ROOT if root is None else root
    if root == _PACKAGED:
        root = _packaged_owners().get(path.parts[:3], root)
    return root.joinpath(*path.parts)


def normalized(parameters: Any) -> Any:
    """JSON representation, including the conversion of tuples to lists."""
    return json.loads(json.dumps(parameters, sort_keys=True, allow_nan=False))


def parameter_key(parameters: Any) -> str:
    blob = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def generator_sources() -> list[Path]:
    return [Path(__file__).resolve(), *sorted(_TASKS.glob("*/assets/**/*.py"))]


@functools.lru_cache(maxsize=1)
def generator_digest() -> str:
    """Invalidate cached variants on edits to any task or shared generator."""
    digest = hashlib.sha256()
    for path in generator_sources():
        digest.update(path.relative_to(_TASKS.parent).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def write_metadata(directory: Path, parameters: dict) -> None:
    metadata = {"asset_version": ASSET_VERSION, "license": "MIT", "units": "m", "parameters": parameters}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def _matches(directory: Path, parameters: dict) -> bool:
    metadata = directory / "metadata.json"
    if not (directory / "model.xml").is_file() or not metadata.is_file():
        return False
    recorded = json.loads(metadata.read_text())
    return recorded.get("asset_version") == ASSET_VERSION and recorded.get("parameters") == normalized(parameters)


def resolve_model(relative: str, parameters: dict, build: Callable[[Path], None]) -> Path:
    """Return a packaged MJCF or atomically build a parameter-specific cached variant."""
    packaged = asset_path(relative)
    if _matches(packaged, parameters):
        return packaged / "model.xml"
    cached = cache_dir("models", relative, parameter_key({"parameters": parameters, "generators": generator_digest()}))
    if not _matches(cached, parameters):
        # Each process writes to its own temporary directory; readers never see partial assets.
        with TemporaryDirectory(prefix=".build-", dir=cached.parent) as tmp:
            staging = Path(tmp) / "asset"
            staging.mkdir()
            build(staging)
            write_metadata(staging, parameters)
            if not (staging / "model.xml").is_file():
                raise RuntimeError("asset generator did not produce model.xml")
            # cache_dir created an empty directory. Leave completed concurrent builds intact.
            try:
                staging.replace(cached)
            except OSError:
                if not _matches(cached, parameters):
                    raise
    return cached / "model.xml"


def write_manifest(root: Path) -> dict:
    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {"asset_version": ASSET_VERSION, "license": "MIT", "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def check_assets(root: Path | None = None) -> list[str]:
    """Return missing, modified or unrecorded files; hashes cover every portable asset."""
    root = ASSET_ROOT if root is None else root
    path = root / "manifest.json"
    if not path.is_file():
        return ["manifest.json missing"]
    manifest = json.loads(path.read_text())
    problems = []
    if manifest.get("asset_version") != ASSET_VERSION:
        problems.append("unsupported asset version")
    try:
        files = asset_files(root)
    except ValueError as exc:
        return [str(exc)]
    for name, expected in manifest["files"].items():
        p = files.get(name)
        if p is None:
            problems.append(f"{name}: missing")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            problems.append(f"{name}: checksum mismatch")
    actual = files.keys() - {"manifest.json"}
    problems.extend(f"{name}: unrecorded" for name in sorted(actual - manifest["files"].keys()))
    return problems


def export_assets(destination: Path) -> Path:
    """Copy a verified library, retaining all relative paths. Never overwrite a destination."""
    problems = check_assets()
    if problems:
        raise ValueError("asset verification failed: " + "; ".join(problems))
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in asset_files().items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return destination


def subset_digest(directories: tuple[str, ...], *, root: Path | None = None) -> str:
    """SHA-256 over the manifest entries under ``directories`` (library-relative, each non-empty)."""
    root = ASSET_ROOT if root is None else root
    # Each verification still reads the file. Key reuse on its full contents,
    # so a replacement with the same path, size and timestamp cannot go unnoticed.
    return _subset_digest((root / "manifest.json").read_text(), tuple(directories))


@functools.lru_cache(maxsize=8)
def _subset_digest(manifest: str, directories: tuple[str, ...]) -> str:
    files = json.loads(manifest)["files"]
    selected: dict[str, str] = {}
    for directory in directories:
        prefix = _relative(directory).as_posix() + "/"
        matched = {name: digest for name, digest in files.items() if name.startswith(prefix)}
        if not matched:
            raise ValueError(f"no manifest entries under {directory!r}")
        selected.update(matched)
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def asset_identity() -> dict[str, str]:
    """Record the exact packaged library alongside a run's task/config/robot versions."""
    manifest = (ASSET_ROOT / "manifest.json").read_bytes()
    return {"assets_version": ASSET_VERSION, "assets_manifest_sha256": hashlib.sha256(manifest).hexdigest()}
