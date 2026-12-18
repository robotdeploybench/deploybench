"""The one parameterised viewer: every task declares a view, the scoreboards count, headless runs verify."""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
pytest.importorskip("mink")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.registry import _resolve, registered_tasks, spec  # noqa: E402
from deploybench.sim import viewer  # noqa: E402

pytestmark = pytest.mark.mujoco

TASKS = sorted(registered_tasks())


def test_every_task_has_a_view_and_its_hooks_resolve():
    for task_id in TASKS:
        view = _resolve(spec(task_id).viewer)
        module, _, attr = view.expert.partition(":")
        assert hasattr(__import__(module, fromlist=[attr]), attr)
        assert view.env_module.startswith("deploybench.tasks.")


def test_scoreboards_count_events():
    tally = dict.fromkeys(_resolve(spec("BoxPacking-v0").viewer).tally, 0)
    view = _resolve(spec("BoxPacking-v0").viewer)
    assert view.on_event({"type": "packed", "t": 1.0, "layer": 0}, tally).startswith("t=")
    view.on_event({"type": "unpacked", "t": 2.0}, tally)
    view.on_event({"type": "packed", "t": 3.0, "layer": 0}, tally)
    assert tally["packed"] == 1
    art = _resolve(spec("ArtichokeLoading-v0").viewer)
    t2 = dict.fromkeys(art.tally, 0)
    assert "UPRIGHT" in art.on_event({"type": "hole", "t": 1.0, "result": "loaded", "upright": True}, t2)
    art.on_event({"type": "hole", "t": 2.0, "result": "missed"}, t2)
    assert t2 == {"holes": 2, "loaded": 1, "upright": 1}


@pytest.mark.parametrize("task_id", TASKS)
def test_insets_render_for_every_task_with_cameras(task_id):
    view = _resolve(spec(task_id).viewer)
    if not view.cameras:
        pytest.skip("this task's view has no insets")
    from deploybench.core.registry import build

    env = build(task_id)
    try:
        env.reset(seed=0)
        viewport = SimpleNamespace(left=0, bottom=0, width=1200, height=800)
        tiles = viewer._insets(env, viewport, view)
        assert len(tiles) == len(view.cameras) and all(img.ndim == 3 and img.shape[2] == 3 for _, img in tiles)
    finally:
        env.close()


@pytest.mark.parametrize("task_id", TASKS)
def test_headless_watch_writes_a_verifiable_run(task_id, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(seconds=3.0, seed=0, level=None, controller="hold", robot=None, headless=True)
    assert viewer.watch(task_id, args) == 0
    runs = list((tmp_path / "runs" / "watch").iterdir())
    assert len(runs) == 1
    ok, problems = verify_run(runs[0])
    assert ok, problems


@pytest.mark.parametrize("task_id", TASKS)
def test_viewer_selects_the_default_and_level_experts(task_id, monkeypatch):
    view = _resolve(spec(task_id).viewer)
    selected = []

    def record(name, args, controller):
        selected.append((name, args.robot, controller))
        return 0

    monkeypatch.setattr(viewer, "_run_session_view", record)
    from deploybench.embodiments.catalog import ids_for_task

    for robot in (None, *ids_for_task(task_id)):
        for level, expert in [(None, view.expert), *view.level_experts.items()]:
            args = argparse.Namespace(level=level, controller=None, robot=robot, headless=True)
            assert viewer.watch(task_id, args) == 0
            assert selected[-1] == (task_id, robot, expert)
