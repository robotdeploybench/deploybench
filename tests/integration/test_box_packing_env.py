"""BoxPacking-v0 env on MuJoCo: scene build, reset, action contract, cameras, determinism, expert."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the first mujoco import
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")

import numpy as np  # noqa: E402

from deploybench.assets.environments.packing_hall import model as packing_hall  # noqa: E402
from deploybench.assets.fixtures.packing_bench import model as packing_bench  # noqa: E402
from deploybench.assets.fixtures.shipping_carton import model as shipping_carton  # noqa: E402
from deploybench.assets.library import ASSET_ROOT, check_assets  # noqa: E402
from deploybench.assets.objects.product_box import model as product_box  # noqa: E402
from deploybench.tasks.box_packing.config import BoxPackingTaskConfig  # noqa: E402
from deploybench.tasks.box_packing.env import CONTROL_DT, BoxPackingEnv, make_env  # noqa: E402
from deploybench.tasks.box_packing.expert import make_expert  # noqa: E402
from deploybench.tasks.box_packing.scene import build_scene  # noqa: E402

pytestmark = [pytest.mark.mujoco]

FR3_DUO = "franka_fr3_duo_robotiq2f85"


@pytest.fixture(scope="module")
def env():
    e = make_env()
    yield e
    e.close()


def _steps(seconds: float) -> int:
    return round(seconds / CONTROL_DT)


def test_new_models_are_packaged_standalone_and_the_manifest_matches():
    assert check_assets() == []
    for rel in ("fixtures/packing_bench/v0", "fixtures/shipping_carton/v0", "objects/product_box/v0"):
        model = mujoco.MjModel.from_xml_path(str(ASSET_ROOT / rel / "model.xml"))
        assert model.nbody > 1


def test_scene_has_a_capped_number_of_free_bodies(env):
    m = env.sim.model
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == env.cfg.box.n_pool == 50
    assert m.nbody < 120  # light: boxes, carton, bench, station and the robot


def test_default_scene_loads_packaged_assets_without_generating(monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        raise AssertionError("default scene attempted procedural generation")

    monkeypatch.setattr(product_box, "box_mjcf", unexpected)
    monkeypatch.setattr(shipping_carton, "carton_mjcf", unexpected)
    monkeypatch.setattr(packing_bench, "bench_mjcf", unexpected)
    monkeypatch.setattr(packing_hall, "hall_mjcf", unexpected)
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))
    model, info = build_scene(BoxPackingTaskConfig())
    assert len(info.boxes) == 50 and model.nbody == 55  # world, bench, hall, carton, station, 50 boxes
    assert list(tmp_path.iterdir()) == []


def test_custom_box_size_uses_the_cache_and_keeps_packaged_assets(monkeypatch, tmp_path):
    monkeypatch.setenv("DEPLOYBENCH_CACHE", str(tmp_path))
    cfg = BoxPackingTaskConfig()
    cfg.box.thickness = 0.03
    model, info = build_scene(cfg)
    assert model.geom("box_000/shell").size[2] == pytest.approx(0.015)
    assert list((tmp_path / "models/objects/product_box/v0").rglob("model.xml"))
    assert check_assets() == []


def test_physical_scene_builder_does_not_import_the_task_process():
    code = (
        "import sys; import deploybench.assets.scenes.box_packing.workcell; "
        "assert not any(m in sys.modules for m in ("
        "'deploybench.tasks.box_packing.dynamics', 'deploybench.tasks.box_packing.env', "
        "'deploybench.tasks.box_packing.session', 'deploybench.tasks.box_packing.config'))"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("robot", [None, FR3_DUO])
def test_reset_puts_every_robot_card_at_rest_without_contacts(robot):
    e = make_env(robot=robot)
    try:
        obs, info = e.reset(seed=0)
        assert info["robot_contacts"] == [] and info["seed"] == 0
        assert obs["time"] == 0.0 and obs["carton_present"] and obs["carton_count"] == 0
        assert obs["tcp_pos"].shape == (len(e.arm_names), 3) and np.all(obs["gripper_cmd"] == -1.0)
        assert obs["box_active"].sum() == 48 and obs["box_pos"].shape == (50, 3)
        for _ in range(_steps(1.0)):  # the rest pose is stable
            obs, *_ = e.step(None)
        assert e.process.counts["spilled"] == e.process.counts["dropped"] == 0
    finally:
        e.close()


def test_action_shape_is_validated(env):
    env.reset(seed=0)
    hold = env.hold_action()
    assert hold.shape == (env.action_dim,) == (16,)
    for bad in (hold[:-1], np.append(hold, -1.0), np.tile(hold, 2), hold * np.nan):
        with pytest.raises(ValueError):
            env.step(bad)
    assert env.process.time == 0.0  # a rejected action does not advance the station


def test_none_and_hold_actions_keep_the_tool_still(env):
    obs, _ = env.reset(seed=0)
    p0 = obs["tcp_pos"].copy()
    for _ in range(_steps(2.0)):
        obs, *_ = env.step(None)
    np.testing.assert_allclose(obs["tcp_pos"], p0, atol=1e-6)
    for _ in range(_steps(2.0)):
        obs, *_ = env.step(env.hold_action())
    assert np.abs(obs["tcp_pos"] - p0).max() < 2e-3


def test_tcp_target_moves_the_tool(env):
    obs, _ = env.reset(seed=0)
    p0 = obs["tcp_pos"][0].copy()
    action = env.hold_action()
    action[:3] += (0.05, -0.04, -0.15)
    for _ in range(_steps(1.5)):
        obs, *_ = env.step(action)
    assert np.linalg.norm(obs["tcp_pos"][0] - action[:3]) < 0.01 and np.linalg.norm(obs["tcp_pos"][0] - p0) > 0.1


def test_nothing_happens_unless_the_robot_acts_and_there_is_no_horizon(env):
    obs, _ = env.reset(seed=0)
    rewards = 0.0
    for _ in range(_steps(10.0)):
        obs, reward, terminated, truncated, info = env.step(None)
        rewards += reward
        assert not terminated and not truncated and info["events"] == []
    assert rewards == 0.0 and obs["time"] == pytest.approx(10.0)
    snap = env.process.snapshot()
    assert (snap.supply_side >= 0).sum() == 48 and snap.at_rest[snap.active].all()  # the supplies stay put


@pytest.mark.slow  # the first offscreen context costs ~3 s
def test_every_camera_renders(env):
    env.reset(seed=0)
    assert {"ego", "top", "carton", "overview", "robot/left/wrist_cam", "robot/right/wrist_cam"} <= set(
        env.scene.cameras
    )
    for cam in env.scene.cameras:
        img = env.render(cam, 160, 120)
        assert img.shape == (120, 160, 3) and img.dtype == np.uint8
        assert img.std() > 10, f"camera {cam} renders a flat image"
    w, h = env.render_size
    assert env.render().shape == (h, w, 3)


def _scripted_run(e: BoxPackingEnv, seed: int):
    """3 s of a fixed action sequence: both tools circle over the bench and toggle the grippers."""
    e.reset(seed=seed)
    base = e.hold_action()
    events = []
    for i in range(_steps(3.0)):
        a = base.copy()
        for k in (0, 8):
            a[k : k + 3] += 0.04 * np.array([np.sin(0.3 * i), np.cos(0.3 * i) - 1.0, -0.5])
            a[k + 7] = 1.0 if (i // 15) % 2 else -1.0
        obs, _, _, _, info = e.step(a)
        events += info["events"]
    return events, obs["box_pos"], obs["box_quat"], obs["robot_qpos"]


def _assert_same(a, b) -> None:
    assert a[0] == b[0]
    for x, y in zip(a[1:], b[1:], strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.slow
def test_same_seed_same_actions_same_session():
    runs = []
    for _ in range(2):
        e = make_env()
        runs.append(_scripted_run(e, seed=7))
        e.close()
    _assert_same(runs[0], runs[1])


@pytest.mark.slow
def test_reset_twice_same_seed_same_session():
    e = make_env()
    try:
        first = _scripted_run(e, seed=7)
        second = _scripted_run(e, seed=7)
    finally:
        e.close()
    _assert_same(first, second)


def test_different_seeds_give_different_supplies(env):
    positions = []
    for seed in (0, 1):
        obs, _ = env.reset(seed=seed)
        positions.append(obs["box_pos"][obs["box_active"]])
    assert np.abs(positions[0] - positions[1]).max() > 5e-4  # millimetres: the scatter of each block


@pytest.mark.slow
def test_expert_packs_boxes_on_a_seed_it_was_not_tuned_on():
    """A 45 s smoke of the scripted reference (seed 100): boxes get packed and nothing has to be reworked."""
    e = make_env()
    try:
        obs, _ = e.reset(seed=100)
        ctl = make_expert()
        ctl.reset(e, obs)
        events = []
        for _ in range(_steps(45.0)):
            obs, _, _, _, info = e.step(ctl.act(obs))
            events += info["events"]
    finally:
        e.close()
    packed = [ev for ev in events if ev["type"] == "packed"]
    assert len(packed) >= 6, f"only {len(packed)} boxes packed in 45 s"
    assert not [ev for ev in events if ev["type"] in ("rework", "dropped")]


def test_box_visuals_do_not_change_the_physics(tmp_path, env):
    """The sleeve and the tray are visual only: mass, inertia and the sleep length match the bare collision box."""
    import re
    import shutil

    from deploybench.assets.scenes.workcell_common import sleep_length_of

    shutil.copytree(ASSET_ROOT / "objects/product_box/v0", tmp_path / "box")
    text = (tmp_path / "box/model.xml").read_text()
    bare = re.sub(r'\s*<geom name="vis"[^>]*/>', "", text)
    assert 'name="vis"' not in bare and 'name="vis"' in text
    (tmp_path / "box/bare.xml").write_text(bare)
    full = mujoco.MjModel.from_xml_path(str(tmp_path / "box/model.xml"))
    plain = mujoco.MjModel.from_xml_path(str(tmp_path / "box/bare.xml"))
    np.testing.assert_array_equal(full.body_mass, plain.body_mass)
    np.testing.assert_array_equal(full.body_inertia, plain.body_inertia)
    # The mesh changes MuJoCo's estimate of the rotational sleep length. The packaged value
    # and every free box in the task must instead use the length of the bare collision box.
    assert sleep_length_of(tmp_path / "box/model.xml") == plain.dof_length[3]
    model = env.sim.model
    for name in env.scene.boxes:
        start = int(model.body(name).dofadr[0])
        np.testing.assert_array_equal(model.dof_length[start : start + 6], plain.dof_length)


def test_short_product_box_fits_its_sleeve_and_atlas(tmp_path):
    from deploybench.assets.objects.product_box.model import box_mjcf

    path = box_mjcf(tmp_path, width=0.045, length=0.075, thickness=0.028, mass=0.1, friction=0.5)
    model = mujoco.MjModel.from_xml_path(str(path))
    np.testing.assert_allclose(model.geom("shell").size, [0.0225, 0.0375, 0.014])
    assert model.nmesh == 1


@pytest.mark.slow
def test_expert_regrasps_a_box_that_landed_badly_before_the_human_has_to():
    """A box left yawed 25 degrees in the carton right after the arm's release is picked up and packed again."""
    import math

    def run(regrasp: bool):
        from deploybench.tasks.box_packing.expert import ExpertConfig

        e = make_env()
        try:
            obs, _ = e.reset(seed=0)
            ctl = make_expert()
            ctl.cfg = ExpertConfig(regrasp=regrasp)
            ctl.reset(e, obs)
            assert ctl.cfg.regrasp is regrasp
            assert all(arm.cfg is ctl.cfg for arm in ctl.arms)
            events, injected = [], None
            for _ in range(_steps(40.0)):
                if injected is None and obs["time"] >= 9.0 and ctl.arms[0].state == "retreat":
                    snap = e.process.snapshot()
                    injected = int(np.flatnonzero(snap.supply_side == 0)[0])
                    # first free slot of the left half's second row: no neighbours (among them the fingers cannot reach a skewed box)
                    for k in range(e.cfg.carton.cols // 2, e.cfg.carton.cols):
                        x, y, z = e.cfg.carton_slot(0, k, 0)
                        near = [
                            j for j in np.flatnonzero(snap.in_carton) if np.linalg.norm(snap.pos[j][:2] - [x, y]) < 0.05
                        ]
                        if not near:
                            break
                    a = math.radians(-90 + 25.0) / 2
                    e.sim.set_body_pose(
                        e.scene.boxes[injected], np.array([x, y, z + 0.004]), np.array([math.cos(a), 0, 0, math.sin(a)])
                    )
                obs, _, _, _, info = e.step(ctl.act(obs))
                events += info["events"]
            return injected, events
        finally:
            e.close()

    art, without = run(False)
    assert "rework" in [ev["type"] for ev in without if ev.get("art") == art]  # the human takes it out
    art, with_regrasp = run(True)
    kinds = [ev["type"] for ev in with_regrasp if ev.get("art") == art]
    assert "rework" not in kinds and kinds[-1] == "packed"


def test_expert_resets_on_the_reference_robot():
    """The reference robot passes the reach check."""
    e = make_env(robot=None)
    try:
        obs, _ = e.reset(seed=0)
        make_expert().reset(e, obs)
    finally:
        e.close()
