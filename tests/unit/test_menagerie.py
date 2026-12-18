"""Only the robot folders in use are fetched from Menagerie (offline: a local stand-in repository)."""

import subprocess

import pytest

from deploybench.embodiments import menagerie


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    repo = tmp_path / "upstream"
    for folder in ("robot_a", "robot_b"):
        (repo / folder / "assets").mkdir(parents=True)
        (repo / folder / "model.xml").write_text(folder)
        (repo / folder / "assets" / "mesh.obj").write_text("v 0 0 0")

    def git(*args):
        identity = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")
        return subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "models")
    git("config", "uploadpack.allowFilter", "true")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    monkeypatch.setattr(menagerie, "REPO_URL", repo.as_uri())
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("DEPLOYBENCH_MENAGERIE", raising=False)
    return git("rev-parse", "HEAD").strip()


def test_fetches_only_the_requested_folder_once(upstream, monkeypatch):
    path = menagerie.model_path("robot_a/model.xml", upstream)
    assert path.read_text() == "robot_a"
    assert (path.parent / "assets/mesh.obj").is_file()
    assert sorted(p.name for p in path.parents[1].iterdir()) == ["robot_a"]
    monkeypatch.setattr(menagerie, "REPO_URL", "file:///does-not-exist")  # cached: no second fetch
    assert menagerie.model_path("robot_a/model.xml", upstream) == path


def test_a_failed_fetch_leaves_nothing_behind(upstream, tmp_path):
    with pytest.raises((FileNotFoundError, RuntimeError)):
        menagerie.model_path("no_such_robot/model.xml", upstream)
    assert list((tmp_path / "cache").rglob("no_such_robot")) == []
    assert list((tmp_path / "cache").rglob(".fetch-*")) == []


def test_rejects_paths_outside_menagerie():
    with pytest.raises(ValueError):
        menagerie.model_path("../secret")
