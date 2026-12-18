"""Standalone assets compile after relocation; default scenes do not run generators."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest

mujoco = pytest.importorskip("mujoco")

from deploybench.assets.fixtures.artichoke_peeler import model as peeler  # noqa: E402
from deploybench.assets.fixtures.robot_table import model as robot_table  # noqa: E402
from deploybench.assets.library import ASSET_ROOT, check_assets  # noqa: E402
from deploybench.assets.objects.artichoke import model as artichoke  # noqa: E402
from deploybench.assets.scenes.artichoke_loading.blueprint import SCENE  # noqa: E402
from deploybench.core.registry import registered_tasks, spec  # noqa: E402
from deploybench.tasks.artichoke.config import ArtichokeTaskConfig  # noqa: E402
from deploybench.tasks.artichoke.scene import build_scene  # noqa: E402

pytestmark = pytest.mark.mujoco


def _declared_model_dirs() -> set[str]:
    """Model directories the registered tasks declare in ``TaskSpec.assets`` (scene blueprints hold no model)."""
    return {d for task_id in registered_tasks() for d in spec(task_id).assets if not d.startswith("scenes/")}


def test_every_model_is_standalone_and_uses_relative_asset_paths():
    models = list(ASSET_ROOT.rglob("model.xml"))
    # the number of models is derived, never written down: the manifest lists every portable file, and every
    # model belongs to a directory some registered task declares in its ``assets``
    manifest = json.loads((ASSET_ROOT / "manifest.json").read_text())["files"]
    assert len(models) == sum(1 for name in manifest if name.endswith("/model.xml")) > 0
    declared = _declared_model_dirs()
    for directory in declared:
        assert any(m.is_relative_to(ASSET_ROOT / directory) for m in models), f"{directory}: no model.xml"
    orphans = [
        m.relative_to(ASSET_ROOT).as_posix()
        for m in models
        if not any(m.is_relative_to(ASSET_ROOT / d) for d in declared)
    ]
    assert not orphans, f"models no registered task declares: {orphans[:5]}"
    for path in models:
        for element in ET.parse(path).iter():
            file = element.get("file")
            if file is not None:
                assert not file.startswith("/")
                assert (path.parent / file).is_file()
        model = mujoco.MjModel.from_xml_path(str(path))
        assert model.nbody > 1


def test_relocated_object_preserves_physics_and_appearance(tmp_path):
    catalog = json.loads((ASSET_ROOT / "objects/artichoke/v0/catalog.json").read_text())
    relative = catalog["objects"][0]["model"]
    source = ASSET_ROOT / "objects/artichoke/v0" / relative
    shutil.copytree(source.parent, tmp_path / "relocated")
    original = mujoco.MjModel.from_xml_path(str(source))
    copied = mujoco.MjModel.from_xml_path(str(tmp_path / "relocated/model.xml"))
    import numpy as np

    for field in ("body_mass", "body_inertia", "mesh_vert", "mesh_face", "mesh_texcoord", "tex_data"):
        np.testing.assert_array_equal(getattr(original, field), getattr(copied, field))
    assert copied.body("body").mass[0] == pytest.approx(catalog["objects"][0]["mass"])


def test_default_scene_loads_packaged_assets_without_generating(monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        raise AssertionError("default scene attempted procedural generation")

    monkeypatch.setattr(artichoke, "make_artichoke", unexpected)
    monkeypatch.setattr(peeler, "machine_mjcf", unexpected)
    monkeypatch.setattr(robot_table, "table_mjcf", unexpected)
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))
    model, info = build_scene(ArtichokeTaskConfig())
    assert len(info.artichokes) == 80 and model.nbody == 85  # 80 heads + machine, station, room
    assert list(tmp_path.iterdir()) == []


def test_custom_fixture_uses_separate_cache_and_preserves_packaged_assets(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))
    geom = replace(ArtichokeTaskConfig().geom, slot_h=0.150)
    first = peeler.peeler_asset(geom)
    assert first.is_relative_to(tmp_path)
    assert peeler.peeler_asset(geom) == first
    assert mujoco.MjModel.from_xml_path(str(first)).nbody > 1
    assert check_assets() == []


def test_custom_object_parameters_are_exported_to_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))
    cfg = ArtichokeTaskConfig()
    cfg.artichoke.n_pool = 1
    cfg.artichoke.shape_seed = 123
    model, info = build_scene(cfg)
    assert len(info.artichokes) == 1
    assert model.body(info.artichokes[0]).mass[0] == pytest.approx(info.art_mass[0])
    exported = list((tmp_path / "models/objects/artichoke/v0").rglob("model.xml"))
    assert len(exported) == 1
    assert mujoco.MjModel.from_xml_path(str(exported[0])).nbody == 2
    assert check_assets() == []


def test_physical_scene_builder_does_not_import_task_process():
    code = (
        "import sys; import deploybench.assets.scenes.artichoke_loading.workcell; "
        "assert not any(m in sys.modules for m in ("
        "'deploybench.tasks.artichoke.dynamics', 'deploybench.tasks.artichoke.env', "
        "'deploybench.tasks.artichoke.session', 'deploybench.tasks.artichoke.config'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_scene_uses_fixture_and_object_references_from_blueprint(tmp_path, monkeypatch):
    from deploybench.assets import library

    root = tmp_path / "assets"
    shutil.copytree(ASSET_ROOT, root)
    references = [
        ("fixtures", "machine", "fixtures/alternate_machine/v0"),
        ("fixtures", "station", "fixtures/alternate_station/v0"),
        ("objects", "artichoke", "objects/alternate_artichoke/v0"),
    ]
    for group, name, relative in references:
        source = root / SCENE[group][name]
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        monkeypatch.setitem(SCENE[group], name, relative)
    monkeypatch.setattr(library, "ASSET_ROOT", root)
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path / "cache"))

    def unexpected(*args, **kwargs):
        raise AssertionError("scene ignored the model directories in its blueprint")

    monkeypatch.setattr(artichoke, "make_artichoke", unexpected)
    monkeypatch.setattr(peeler, "machine_mjcf", unexpected)
    monkeypatch.setattr(robot_table, "table_mjcf", unexpected)
    cfg = ArtichokeTaskConfig()
    cfg.artichoke.n_pool = 1
    model, info = build_scene(cfg)
    assert len(info.artichokes) == 1 and model.nbody == 6  # head, machine, station, room, world + 1
    assert not (tmp_path / "cache").exists()
