"""The dataset intake tool: pinned downloads, the report, and the guarantee that footage never lands in the repo.

The network is mocked; nothing here downloads.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from deploybench.analysis import intake_dataset as intake

REPO = Path(__file__).resolve().parents[2]
SHA = "a" * 40
INFO = {
    "codebase_version": "v3.0",
    "fps": 30,
    "total_episodes": 2,
    "total_frames": 600,
    "features": {
        "observation.state": {"dtype": "float32", "shape": [7]},
        "observation.images.head_cam": {"dtype": "video", "shape": [3, 720, 960]},
    },
}


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def network(monkeypatch):
    """Serve a tiny fake dataset; record the URLs asked for."""
    files = {"README.md": b"---\nlicense: cc-by-4.0\n---\n", "meta/info.json": json.dumps(INFO).encode()}
    asked: list[str] = []

    def fake_get(url):
        asked.append(url)
        for name, body in files.items():
            if url.endswith(f"/resolve/{SHA}/{name}"):
                return _Response(body)
        raise intake.urllib.error.HTTPError(url, 404, "not found", None, None)

    def fake_api(path):
        if "/tree/" in path:
            return [{"type": "file", "path": "README.md", "size": 5}, {"type": "directory", "path": "meta"}]
        return {"sha": SHA, "cardData": {"license": "cc-by-4.0"}}

    monkeypatch.setattr(intake, "_get", fake_get)
    monkeypatch.setattr(intake, "api_json", fake_api)
    return asked


def test_the_datasets_folder_is_git_ignored_and_footage_destinations_are_checked():
    assert intake.is_git_ignored(REPO / "datasets" / "owner_name", REPO)
    assert not intake.is_git_ignored(REPO / "deploybench" / "scripts" / "x", REPO)
    intake.check_destination(REPO / "datasets" / "owner_name", must_be_ignored=True)
    with pytest.raises(SystemExit):
        intake.check_destination(REPO / "deploybench" / "footage", must_be_ignored=True)
    with pytest.raises(SystemExit):  # contact sheets may never be inside the repository, even in datasets/
        intake.check_destination(REPO / "datasets" / "sheets", must_be_ignored=False)
    intake.check_destination(Path("/tmp/deploybench-sheets"), must_be_ignored=False)  # a scratch directory: fine


def test_default_sheet_directory_is_outside_the_repo():
    assert not intake.default_sheet_dir().resolve().is_relative_to(REPO.resolve())


def test_revision_is_resolved_and_files_are_pinned(network, tmp_path):
    sha, record = intake.resolve_revision("owner/name", None)
    assert sha == SHA and record["cardData"]["license"] == "cc-by-4.0"
    path = intake.download("owner/name", sha, "meta/info.json", tmp_path)
    assert json.loads(path.read_text())["fps"] == 30
    assert network[-1].endswith(f"/datasets/owner/name/resolve/{SHA}/meta/info.json")
    intake.download("owner/name", sha, "meta/info.json", tmp_path)  # already there: not fetched again
    assert len(network) == 1


@pytest.mark.parametrize("bad", ["../x", "/etc/passwd", "a/../../b"])
def test_unsafe_file_names_are_refused(bad, tmp_path):
    with pytest.raises(ValueError):
        intake.download("owner/name", SHA, bad, tmp_path)


def test_a_missing_file_is_a_clean_error_and_leaves_no_partial_file(network, tmp_path):
    with pytest.raises(SystemExit):
        intake.download("owner/name", SHA, "meta/tasks.parquet", tmp_path)
    assert not list(tmp_path.rglob("*.part")) and not (tmp_path / "meta/tasks.parquet").exists()


def test_main_writes_revision_and_prints_the_report(network, tmp_path, capsys):
    root = tmp_path / "datasets"
    assert intake.main(["owner/name", "--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert (root / "owner_name" / "REVISION").read_text().strip() == SHA
    assert "licence    cc-by-4.0" in out and "episodes   2" in out and "fps        30" in out
    assert "observation.images.head_cam" in out and "video" in out and "(3, 720, 960)" in out


def test_main_lists_files_and_rejects_bad_ids(network, tmp_path, capsys):
    assert intake.main(["owner/name", "--list", "--root", str(tmp_path)]) == 0
    assert "README.md" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        intake.main(["not-a-repo-id"])


def test_tasks_and_instruction_per_episode_come_from_parquet(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    (tmp_path / "meta/episodes/chunk-000").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(json.dumps(INFO))
    pq.write_table(pa.table({"task_index": [0, 1], "task": ["Sort.", "Drill."]}), tmp_path / "meta/tasks.parquet")
    pq.write_table(
        pa.table({"episode_index": [0, 1], "length": [300, 300], "tasks": [["Sort."], ["Drill."]]}),
        tmp_path / intake.EPISODE_TABLE,
    )
    report = intake.describe(tmp_path, {"cardData": {"license": "cc-by-4.0"}}, SHA)
    assert "0: Sort." in report and "episode    1" in report and "Drill." in report and "10.0 s" in report


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_contact_sheet_is_written_by_ffmpeg(tmp_path):
    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10", "-t", "3", str(video)],
        check=True,
    )
    sheet = intake.contact_sheet(video, tmp_path / "sheet.jpg", start=0.0, duration=3.0, frames=6, columns=3)
    assert sheet.is_file() and sheet.stat().st_size > 1000
