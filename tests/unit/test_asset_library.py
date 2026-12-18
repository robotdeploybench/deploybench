"""Portable assets are versioned, complete, verifiable and usable without a simulator."""

import json
from pathlib import Path

import pytest

from deploybench.cli import main
from deploybench.core import assets as library
from deploybench.embodiments import catalog
from deploybench.tasks.artichoke.assets.blueprint import CAMERAS, LAYOUT, REST_POSES


def test_packaged_library_is_complete_and_verified():
    assert library.check_assets() == []
    assert len(list((library.asset_path("objects/artichoke/v0")).glob("*/model.xml"))) == 80
    assert tuple(CAMERAS) == ("video1", "video2_wide", "overview", "top")
    assert (LAYOUT["table_h"], LAYOUT["table_w"], LAYOUT["table_d"], LAYOUT["table_t"]) == (0.90, 0.92, 0.36, 0.04)
    assert set(REST_POSES) == {"i2rt_yam_bimanual"}
    identity = library.asset_identity()
    assert identity["assets_version"] == library.ASSET_VERSION
    # The published YAM-5 cohorts pin the full library, including its README.
    assert identity["assets_manifest_sha256"] == "61b92b1592bc210753f47355942929e60eb2fe2357a6234ee3039a983ebff77d"


def test_workcell_poses_cover_exactly_the_supported_manipulators():
    assert catalog.ids() == ("i2rt_yam_bimanual", "franka_fr3_duo_robotiq2f85")
    assert catalog.workcell_ids() == (
        "aloha_bimanual",
        "franka_panda_pair_robotiq2f85",
        catalog.KUKA_PAIR.id,
        catalog.UR5E_PAIR.id,
    )
    for path in (p for k, p in library.asset_files().items() if k.startswith("scenes/") and k.endswith("/scene.json")):
        scene = json.loads(path.read_text())
        assert set(scene["robot_rest_poses"]) == set(catalog.ids_for_task(scene["task_id"])), path


def test_menagerie_sources_match_current_cards():
    yaml = pytest.importorskip("yaml")
    manifest = Path(__file__).resolve().parents[2] / "docs/source_manifest.yaml"
    (models,) = (asset for asset in yaml.safe_load(manifest.read_text())["assets"] if "cards" in asset)
    cards = {row["id"]: row for row in models["cards"]}
    assert set(cards) == set(catalog.ids() + catalog.workcell_ids())
    for name, row in cards.items():
        card = catalog.get(name)
        assert models["commit"] == card.menagerie_commit
        assert row["mjcf"] == card.mjcf
        assert row["license"] == card.license
        assert {item[0] for item in card.attachments} == ({row["attachment"]} if "attachment" in row else set())


def test_manifest_detects_modified_missing_and_unrecorded_files(tmp_path):
    (tmp_path / "model.xml").write_text("original")
    (tmp_path / "texture.png").write_bytes(b"texture")
    library.write_manifest(tmp_path)
    assert library.check_assets(tmp_path) == []
    (tmp_path / "model.xml").write_text("changed")
    (tmp_path / "texture.png").unlink()
    (tmp_path / "extra.txt").write_text("unexpected")
    assert set(library.check_assets(tmp_path)) == {
        "model.xml: checksum mismatch",
        "texture.png: missing",
        "extra.txt: unrecorded",
    }


def test_parameterized_variants_use_cache_without_writing_the_package(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "ASSET_ROOT", tmp_path / "package")
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path / "cache"))
    calls = []

    def build(directory):
        calls.append(directory)
        (directory / "model.xml").write_text('<mujoco model="example"/>')

    model = library.resolve_model("fixtures/example/v0", {"size": (1, 2)}, build)
    assert model.is_relative_to(tmp_path / "cache") and model.is_file()
    assert library.resolve_model("fixtures/example/v0", {"size": [1, 2]}, build) == model
    assert len(calls) == 1
    different = library.resolve_model("fixtures/example/v0", {"size": [2, 3]}, build)
    assert different != model and len(calls) == 2
    assert not library.ASSET_ROOT.exists()


def test_cached_variant_is_rebuilt_when_a_generator_changes_without_a_parameter_change(tmp_path, monkeypatch):
    """The cache key includes the generator sources: a generator edit never serves a stale variant."""
    monkeypatch.setattr(library, "ASSET_ROOT", tmp_path / "package")
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path / "cache"))
    calls = []

    def build(directory):
        calls.append(directory)
        (directory / "model.xml").write_text(f'<mujoco model="build{len(calls)}"/>')

    parameters = {"size": [1, 2]}
    first = library.resolve_model("fixtures/example/v0", parameters, build)
    assert library.resolve_model("fixtures/example/v0", parameters, build) == first and len(calls) == 1
    monkeypatch.setattr(library, "generator_digest", lambda: "edited-generator")  # same parameters, new generator
    second = library.resolve_model("fixtures/example/v0", parameters, build)
    assert second != first and len(calls) == 2
    assert 'model="build2"' in second.read_text()


def test_generator_digest_covers_every_generator_source():
    library.generator_digest.cache_clear()
    sources = library.generator_sources()
    assert len(sources) > 10 and all(p.is_file() for p in sources)
    assert len(library.generator_digest()) == 64
    here = Path(library.__file__).resolve().parents[1]
    callers = {p for p in here.rglob("*.py") if "resolve_model(" in p.read_text()}
    assert callers and callers <= set(sources)


def test_duplicate_logical_directory_is_rejected(tmp_path):
    providers = (tmp_path / "common", tmp_path / "example")
    for provider in providers:
        (provider / "fixtures/table/v0").mkdir(parents=True)
    with pytest.raises(ValueError, match="duplicate asset directory fixtures/table/v0"):
        library._owners(providers)


def test_export_preserves_logical_names_and_checksums(tmp_path):
    out = library.export_assets(tmp_path / "export")
    assert library.check_assets(out) == []
    assert library.asset_files(out).keys() == library.asset_files().keys()
    assert library.asset_path("fixtures/robot_table/v0", root=out) == out / "fixtures/robot_table/v0"


def test_export_is_portable_and_never_overwrites(tmp_path, monkeypatch):
    root = tmp_path / "library"
    root.mkdir()
    (root / "model.xml").write_text('<mujoco model="example"/>')
    library.write_manifest(root)
    monkeypatch.setattr(library, "ASSET_ROOT", root)
    destination = tmp_path / "export"
    assert library.export_assets(destination) == destination
    assert (destination / "model.xml").read_bytes() == (root / "model.xml").read_bytes()
    with pytest.raises(FileExistsError):
        library.export_assets(destination)


def test_cli_assets(capsys):
    assert main(["assets"]) == 0
    assert Path(capsys.readouterr().out.strip()) == library.ASSET_ROOT
    assert main(["assets", "--check"]) == 0
    assert "verified" in capsys.readouterr().out


def test_subset_digest_tracks_contents_even_if_size_and_mtime_are_unchanged(tmp_path):
    import os

    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"files":{"a/mesh":"1","b/mesh":"2"}}')
    original = manifest.stat()
    a = library.subset_digest(("a",), root=tmp_path)
    b = library.subset_digest(("b",), root=tmp_path)
    assert a != b
    assert library.subset_digest(("a",), root=tmp_path) == a
    manifest.write_text('{"files":{"a/mesh":"3","b/mesh":"2"}}')
    os.utime(manifest, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert library.subset_digest(("a",), root=tmp_path) != a
    assert library.subset_digest(("b",), root=tmp_path) == b
    with pytest.raises(ValueError, match="no manifest entries"):
        library.subset_digest(("missing",), root=tmp_path)
    manifest.unlink()
    with pytest.raises(FileNotFoundError):
        library.subset_digest(("a",), root=tmp_path)


def test_builders_cannot_overwrite_another_version(tmp_path):
    from deploybench.tasks.common.assets.build_assets import _build_provider

    def build(root):
        target = root / "objects/part/v0"
        target.mkdir(parents=True)
        (target / "model.xml").write_text("generated")

    _build_provider(tmp_path, build)
    existing = tmp_path / "objects/part/v0/model.xml"
    existing.write_text("first owner")
    with pytest.raises(ValueError, match="duplicate asset directory objects/part/v0"):
        _build_provider(tmp_path, build)
    assert existing.read_text() == "first owner"


def test_task_assets_belong_to_one_task_or_common():
    from collections import defaultdict

    from deploybench import registered_tasks, spec

    consumers = defaultdict(set)
    for task in registered_tasks():
        definition = spec(task)
        package = definition.entry_point.split(".env:")[0]
        for logical in definition.assets:
            consumers[logical].add(package.rsplit(".", 1)[-1])
    for logical, owners in consumers.items():
        owner = "common" if len(owners) > 1 else next(iter(owners))
        assert library.asset_path(logical) == library._TASKS / owner / "assets/data" / logical
