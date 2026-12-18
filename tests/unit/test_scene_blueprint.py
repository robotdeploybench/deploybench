"""Scene blueprints fail early on invalid model references, cameras and layouts."""

import copy
import json

import pytest

from deploybench.assets.library import ASSET_ROOT, asset_path
from deploybench.assets.scenes.artichoke_loading.blueprint import SCENE, load_blueprint


def _write(path, scene):
    path.write_text(json.dumps(scene))
    return path


def test_blueprint_loads_without_changing_source_data(tmp_path):
    loaded = load_blueprint(_write(tmp_path / "scene.json", SCENE))
    assert loaded == SCENE
    loaded["layout"]["table_h"] = 1.0
    assert SCENE["layout"]["table_h"] == 0.90


@pytest.mark.parametrize(
    "reference", ["../outside", "/fixtures/machine", "fixtures/../../outside", ".", "fixtures\\machine"]
)
def test_asset_references_stay_inside_library(reference):
    with pytest.raises(ValueError, match="relative to the library"):
        asset_path(reference)
    assert asset_path("fixtures/artichoke_peeler/v0") == ASSET_ROOT / "fixtures/artichoke_peeler/v0"


def test_missing_fixture_is_reported_before_simulator_loading(tmp_path):
    scene = copy.deepcopy(SCENE)
    scene["fixtures"]["machine"] = "fixtures/missing/v0"
    with pytest.raises(FileNotFoundError, match="fixtures/missing/v0"):
        load_blueprint(_write(tmp_path / "scene.json", scene))


@pytest.mark.parametrize("case", ["schema", "resolution", "camera_orientation", "layout"])
def test_invalid_scene_data_is_rejected(tmp_path, case):
    scene = copy.deepcopy(SCENE)
    if case == "schema":
        scene["schema"] = "unknown"
    elif case == "resolution":
        scene["cameras"]["overview"]["resolution"] = [0, 600]
    elif case == "camera_orientation":
        scene["cameras"]["overview"]["up"] = [0, 0, 0]
    else:
        scene["layout"]["table_h"] = -1
    with pytest.raises(ValueError):
        load_blueprint(_write(tmp_path / "scene.json", scene))
