"""Load and validate the BoxFolding-v0 work-cell blueprint; no simulator dependency."""

from pathlib import Path

from deploybench.core.assets import ASSET_ROOT, asset_path
from deploybench.tasks.common.assets.blueprint import camera_table, read_blueprint

SCENE_PATH = asset_path("scenes/box_folding/v0/scene.json")


def load_blueprint(path: Path = SCENE_PATH, *, asset_root: Path = ASSET_ROOT) -> dict:
    """Read scene data and fail early on missing models or invalid camera/layout values."""
    return read_blueprint(
        path,
        fixtures=("bench", "workshop", "jig"),
        platform=("bench_width", "bench_length", "bench_t", "table_h"),
        objects=("blank",),
        layout=(
            "table_h",
            "bench_length",
            "bench_width",
            "bench_t",
            "blank_x",
            "blank_y",
            "jig_x",
            "jig_y",
            "feed_x",
            "feed_y",
            "out_x",
            "out_y",
        ),
        asset_root=asset_root,
    )


SCENE = load_blueprint()
LAYOUT = SCENE["layout"]
CAMERAS = camera_table(SCENE)
REST_POSES = SCENE["robot_rest_poses"]
