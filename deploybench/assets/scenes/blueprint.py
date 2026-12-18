"""Validate a scene blueprint (``deploybench.scene/1``); no simulator dependency.

Every task blueprint names its fixture and object models, a platform layout, cameras and
robot rest poses. Each task passes the entries it requires.
"""

import json
import math
from pathlib import Path

from deploybench.assets.library import ASSET_ROOT, asset_path


def read_blueprint(
    path: Path,
    *,
    fixtures: tuple[str, ...],
    objects: tuple[str, ...],
    layout: tuple[str, ...],
    asset_root: Path = ASSET_ROOT,
    platform: tuple[str, str, str, str] = ("table_w", "table_d", "table_t", "table_h"),
) -> dict:
    """Read scene data and fail early on missing models or invalid camera/layout values."""
    scene = json.loads(path.read_text())
    if scene.get("schema") != "deploybench.scene/1" or scene.get("units") != "m":
        raise ValueError(f"{path}: expected deploybench.scene/1 in metres")
    for group, names in (("fixtures", fixtures), ("objects", objects)):
        for name in names:
            reference = scene.get(group, {}).get(name)
            if not isinstance(reference, str):
                raise ValueError(f"{path}: missing {group}.{name} model reference")
            directory = asset_path(reference, root=asset_root)
            if not directory.is_dir():
                raise FileNotFoundError(f"{path}: model directory does not exist: {reference}")
    for name in layout:
        value = scene.get("layout", {}).get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{path}: layout.{name} must be finite")
    lay = scene["layout"]
    width, depth, thickness, height = (lay[key] for key in platform)
    if min(width, depth, thickness) <= 0 or height <= thickness:
        raise ValueError(f"{path}: platform dimensions must be positive, its top thinner than its height")
    if not scene.get("cameras"):
        raise ValueError(f"{path}: scene must define cameras")
    for name, camera in scene["cameras"].items():
        for field in ("eye", "lookat", "up"):
            vector = camera.get(field, [])
            if len(vector) != 3 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector):
                raise ValueError(f"{path}: camera {name}.{field} must be a finite xyz vector")
        view = [b - a for a, b in zip(camera["eye"], camera["lookat"], strict=True)]
        up = camera["up"]
        cross = [
            view[1] * up[2] - view[2] * up[1],
            view[2] * up[0] - view[0] * up[2],
            view[0] * up[1] - view[1] * up[0],
        ]
        if sum(x * x for x in cross) == 0:
            raise ValueError(f"{path}: camera {name} needs distinct eye/lookat and a nonparallel up vector")
        resolution = camera.get("resolution", [])
        if len(resolution) != 2 or any(not isinstance(x, int) or x <= 0 for x in resolution):
            raise ValueError(f"{path}: camera {name}.resolution must contain positive width and height")
        fovy = camera.get("fovy")
        if not isinstance(fovy, (int, float)) or not 0 < fovy < 180:
            raise ValueError(f"{path}: camera {name}.fovy must be between 0 and 180 degrees")
    if not isinstance(scene.get("robot_rest_poses"), dict):
        raise ValueError(f"{path}: scene must define robot_rest_poses")
    return scene


def camera_table(scene: dict) -> dict:
    """Blueprint cameras as ``name -> (eye, lookat, resolution, fovy, up)``."""
    return {
        name: (tuple(c["eye"]), tuple(c["lookat"]), tuple(c["resolution"]), c["fovy"], tuple(c["up"]))
        for name, c in scene["cameras"].items()
    }
