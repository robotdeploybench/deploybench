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
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from deploybench.core.paths import cache_dir

ASSET_ROOT = Path(__file__).resolve().parent
ASSET_VERSION = "deploybench.assets/1"


def asset_path(relative: str, *, root: Path | None = None) -> Path:
    """Resolve a portable model-library reference without leaving the asset root."""
    path = PurePosixPath(relative)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError(f"asset reference must be relative to the library: {relative!r}")
    return (ASSET_ROOT if root is None else root).joinpath(*path.parts)


def normalized(parameters: Any) -> Any:
    """JSON representation, including the conversion of tuples to lists."""
    return json.loads(json.dumps(parameters, sort_keys=True, allow_nan=False))


def parameter_key(parameters: Any) -> str:
    blob = json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


@functools.lru_cache(maxsize=1)
def generator_digest() -> str:
    """Invalidate parameterized variants when generator code or master materials change."""
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    inputs = [*here.rglob("*.py"), *(here / "materials").rglob("*.png")]
    for path in sorted(inputs):
        digest.update(path.relative_to(here).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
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


def _portable_files(root: Path) -> Iterator[Path]:
    """Enumerate distributable files, excluding package code and generator-only materials."""
    packaged = root.resolve() == Path(__file__).resolve().parent
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if packaged and ("__pycache__" in relative.parts or path.suffix == ".py" or relative.parts[0] == "materials"):
            continue
        if relative != Path("manifest.json") and path.is_file():
            yield relative


def write_manifest(root: Path) -> dict:
    files = {p.as_posix(): hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sorted(_portable_files(root))}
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
    for name, expected in manifest["files"].items():
        p = root / name
        if not p.is_file():
            problems.append(f"{name}: missing")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            problems.append(f"{name}: checksum mismatch")
    actual = {p.as_posix() for p in _portable_files(root)}
    problems.extend(f"{name}: unrecorded" for name in sorted(actual - manifest["files"].keys()))
    return problems


def export_assets(destination: Path) -> Path:
    """Copy a verified library, retaining all relative paths. Never overwrite a destination."""
    problems = check_assets()
    if problems:
        raise ValueError("asset verification failed: " + "; ".join(problems))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for relative in [Path("manifest.json"), *_portable_files(ASSET_ROOT)]:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ASSET_ROOT / relative, target)
    return destination


def subset_digest(directories: tuple[str, ...], *, root: Path | None = None) -> str:
    """SHA-256 over the manifest entries under ``directories`` (library-relative, each non-empty)."""
    root = ASSET_ROOT if root is None else root
    # Each verification still reads the file. Key reuse on its full contents,
    # so a replacement with the same path, size and timestamp cannot go unnoticed.
    return _subset_digest((root / "manifest.json").read_text(), tuple(directories), root)


@functools.lru_cache(maxsize=8)
def _subset_digest(manifest: str, directories: tuple[str, ...], root: Path) -> str:
    files = json.loads(manifest)["files"]
    selected: dict[str, str] = {}
    for directory in directories:
        prefix = asset_path(directory, root=root).relative_to(root).as_posix() + "/"
        matched = {name: digest for name, digest in files.items() if name.startswith(prefix)}
        if not matched:
            raise ValueError(f"no manifest entries under {directory!r}")
        selected.update(matched)
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def asset_identity() -> dict[str, str]:
    """Record the exact packaged library alongside a run's task/config/robot versions."""
    manifest = (ASSET_ROOT / "manifest.json").read_bytes()
    return {"assets_version": ASSET_VERSION, "assets_manifest_sha256": hashlib.sha256(manifest).hexdigest()}
