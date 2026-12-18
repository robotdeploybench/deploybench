"""Load and validate the screw-sorting work-cell blueprint; no simulator dependency."""

from pathlib import Path

from deploybench.core.assets import ASSET_ROOT, asset_path
from deploybench.tasks.common.assets.blueprint import camera_table, read_blueprint

SCENE_PATH = asset_path("scenes/screw_sorting/v0/scene.json")


def load_blueprint(path: Path = SCENE_PATH, *, asset_root: Path = ASSET_ROOT) -> dict:
    """Read scene data and fail early on missing models or invalid camera/layout values."""
    return read_blueprint(
        path,
        fixtures=("bin", "box", "bench", "station"),
        objects=("screws",),
        layout=(
            "table_h",
            "table_w",
            "table_d",
            "table_t",
            "table_front",
            "bench_front",
            "box_x",
            "box_y",
            "bin_x",
            "bin_y",
        ),  # fmt: skip
        asset_root=asset_root,
    )


SCENE = load_blueprint()
LAYOUT = SCENE["layout"]
CAMERAS = camera_table(SCENE)
REST_POSES = SCENE["robot_rest_poses"]
