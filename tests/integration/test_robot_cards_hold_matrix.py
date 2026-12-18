"""Each compatible robot and task pair runs through the same five-second hold and verification."""

from __future__ import annotations

import importlib

import pytest

mujoco = pytest.importorskip("mujoco")

from deploybench.cli import verify_run  # noqa: E402
from deploybench.core.registry import registered_tasks, spec  # noqa: E402
from deploybench.core.results import read_run  # noqa: E402
from deploybench.embodiments.catalog import ids_for_task  # noqa: E402

pytestmark = pytest.mark.mujoco


SECONDS = 5.0


@pytest.mark.parametrize(
    "task_id,robot",
    [(task, robot) for task in sorted(registered_tasks()) for robot in (None, *ids_for_task(task)[1:])],
)
def test_hold_runs_through_the_same_runner_on_every_compatible_card(task_id, robot, tmp_path):
    runner = importlib.import_module(spec(task_id).runner.partition(":")[0]).run_session
    run = runner(tmp_path / "run", SECONDS, 0, controller="hold", robot=robot)
    manifest, events, summary = read_run(run)
    expected = robot or ids_for_task(task_id)[0]
    assert manifest["task_id"] == task_id and manifest["embodiment"] == expected
    assert manifest["protocol"]["seconds"] == SECONDS and manifest["controller"]["name"] == "hold"
    assert events and summary is not None
    assert verify_run(run)[0]


@pytest.mark.parametrize("task_id", ["BoxPacking-v0", "CamshaftTending-v0"])
def test_generic_stations_reject_the_integrated_aloha_table(task_id):
    mod = importlib.import_module(spec(task_id).entry_point.partition(":")[0])
    with pytest.raises(ValueError, match="requires its own table|requires two independent arms"):
        mod.make_env(robot="aloha_bimanual")


@pytest.mark.parametrize("task_id", sorted(set(registered_tasks()) - {"BoxFolding-v0"}))
def test_fixed_station_and_arm_only_actions(task_id):
    mod = importlib.import_module(spec(task_id).entry_point.partition(":")[0])
    env = mod.make_env(robot="i2rt_yam_bimanual")
    try:
        obs, _ = env.reset(seed=0)
        model = env.sim.model
        assert any(model.body(i).name.startswith("station/") for i in range(model.nbody))
        assert env.action_dim == 16 and "base_pose" not in obs
    finally:
        env.close()


@pytest.mark.parametrize(
    "task_id,card,seconds,event_key,event_value",
    [
        ("BoxPacking-v0", 2, 8, "type", "packed"),
        ("BoxPacking-v0", 1, 6, "type", "packed"),
        ("CamshaftTending-v0", 2, 39, "result", "loaded"),
        ("CamshaftTending-v0", 1, 31, "result", "loaded"),
    ],
)
def test_alternate_expert_uses_physical_tcp_commands(task_id, card, seconds, event_key, event_value):
    import numpy as np

    from deploybench.core.registry import _resolve
    from deploybench.tasks.common.runner import make_controller

    task = spec(task_id)
    env = _resolve(task.entry_point)(robot=ids_for_task(task_id)[card])
    try:
        obs, _ = env.reset(seed=0)
        expert = make_controller(_resolve(task.viewer).expert)
        expert.reset(env, obs)
        initial = obs["tcp_pos"].copy()
        for _ in range(seconds * 20):
            # A planner may fork its own simulation, never move the live robot or workpieces.
            qpos = env.sim.data.qpos.copy()
            qvel = env.sim.data.qvel.copy()
            time = env.sim.data.time
            action = expert.act(obs)
            np.testing.assert_array_equal(qpos, env.sim.data.qpos)
            np.testing.assert_array_equal(qvel, env.sim.data.qvel)
            assert time == env.sim.data.time
            assert action is not None
            assert action.shape == (16,) and np.isfinite(action).all()
            assert np.max(np.abs(action[7::8])) <= 1.000001
            obs, _, _, _, info = env.step(action)
            for pair in env.sim.contacts():
                robot = [name for name in pair if name.startswith("robot/")]
                assert all(name.endswith("_pad") for name in robot), pair
                if len(robot) == 2:
                    assert robot[0].split("/")[1] == robot[1].split("/")[1], pair
            matches = [ev for ev in info["events"] if ev.get(event_key) == event_value]
            if matches:
                break
        else:
            pytest.fail(f"{task_id}: no {event_value} event in {seconds} s")
        assert np.linalg.norm(obs["tcp_pos"] - initial) > 0.02
    finally:
        env.close()


@pytest.mark.parametrize("task_id,card", [("BoxPacking-v0", 1), ("CamshaftTending-v0", 1), ("CamshaftTending-v0", 2)])
def test_franka_and_kuka_mounts_are_seated_on_their_supports(task_id, card):
    import numpy as np

    from deploybench.core.registry import _resolve

    env = _resolve(spec(task_id).entry_point)(robot=ids_for_task(task_id)[card])
    try:
        obs, info = env.reset(seed=0)
        assert not info["robot_contacts"]
        # The environment report excludes robot-robot contacts, including
        # collisions between the two independently mounted Panda wrists.
        assert not [pair for pair in env.sim.contacts() if all(n.startswith("robot/") for n in pair)]
        m, d = env.sim.model, env.sim.data
        if task_id != "CamshaftTending-v0":
            assert env.scene.station_top_half == (0.0, 0.0)
            assert not any(m.body(i).name.startswith("station/") for i in range(m.nbody))
            spine = m.body("robot/franka_spine")
            assert spine.weldid[0] == 0
            assert m.body("robot/base").parentid[0] == spine.id
            assert m.body("robot/base").jntnum[0] == 0
            np.testing.assert_allclose(d.body("robot/base").xpos, [0.12, 0, env.cfg.floor_z + 0.913887], atol=1e-6)
            for name in ("robot/franka_spine_2", "robot/franka_spine_coll"):
                assert _mesh_vertices(m, d, name)[:, 2].min() == pytest.approx(env.cfg.floor_z, abs=1e-4)
            return
        body, mesh = ("link0", "link0_8") if card == 1 else ("base", "link_0")
        centre = env.cfg.layout.conveyor_x
        for i, side in enumerate(("left", "right")):
            base = d.body(f"robot/{side}/{body}")
            assert base.xmat[0] == pytest.approx(-1 if i == 0 else 1)
            assert abs(obs["tcp_pos"][i, 0] - centre) < abs(base.xpos[0] - centre)
            station = "station_far/" if side == "left" else "station/"
            deck = m.geom(station + "top")
            plate = m.geom(station + "plate")
            deck_pos, plate_pos = d.geom_xpos[deck.id], d.geom_xpos[plate.id]
            assert np.all(abs(plate_pos[:2] - deck_pos[:2]) + plate.size[:2] <= deck.size[:2])
            assert plate_pos[2] - plate.size[2] == pytest.approx(deck_pos[2] + deck.size[2])
            for bolt in ("bolt00", "bolt01", "bolt10", "bolt11"):
                head = m.geom(station + bolt)
                offset = abs(d.geom_xpos[head.id, :2] - plate_pos[:2])
                assert np.all(offset + head.size[0] < plate.size[:2])
            world = _mesh_vertices(m, d, f"robot/{side}/{mesh}")
            assert world[:, 2].min() == pytest.approx(plate_pos[2] + plate.size[2], abs=1e-4)
            assert np.all(abs(world[:, :2] - plate_pos[:2]) < plate.size[:2])
    finally:
        env.close()


@pytest.mark.parametrize("task_id", ["ArtichokeLoading-v0", "ScrewSorting-v0"])
@pytest.mark.parametrize("robot", ["franka_fr3_duo_robotiq2f85", "franka_panda_pair_robotiq2f85", "aloha_bimanual"])
def test_yam_only_workcells_reject_unsupported_robots(task_id, robot):
    from deploybench.core.registry import _resolve

    assert ids_for_task(task_id) == ("i2rt_yam_bimanual",)
    with pytest.raises(ValueError, match="supports only i2rt_yam_bimanual"):
        _resolve(spec(task_id).entry_point)(robot=robot)


def _mesh_vertices(m, d, mesh_name):
    import numpy as np

    mesh = m.mesh(mesh_name)
    (g,) = np.flatnonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_dataid == mesh.id))
    start = m.mesh_vertadr[mesh.id]
    vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh.id]]
    world = vertices @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return world


@pytest.mark.parametrize(
    "task_id,robot,mesh,bore",
    [
        ("CamshaftTending-v0", "franka_panda_pair_robotiq2f85", "link0_8", 0.0044),
        ("CamshaftTending-v0", "kuka_iiwa14_pair_robotiq2f85", "link_0", 0.0055),
        ("BoxPacking-v0", "ur5e_pair_robotiq2f85", "base_1", 0.0045),
    ],
)
def test_base_screws_seat_on_visible_flange_bores(task_id, robot, mesh, bore):
    import numpy as np

    from deploybench.core.registry import _resolve

    env = _resolve(spec(task_id).entry_point)(robot=robot)
    try:
        env.reset(seed=0)
        m, d = env.sim.model, env.sim.data
        shared = task_id == "BoxPacking-v0"
        for i, side in enumerate(("left", "right")):
            vertices = _mesh_vertices(m, d, f"robot/{side}/{mesh}")
            station = "station_far/" if side == "left" and not shared else "station/"
            for hole in ("00", "01", "10", "11"):
                name = f"{station}base_screw_{i if shared else 0}_{hole}"
                for suffix in ("", "_washer", "_socket"):
                    geom = m.geom(name + suffix)
                    assert geom.group[0] == 2 and not geom.contype[0] and not geom.conaffinity[0]
                washer = m.geom(name + "_washer")
                x, y, z = d.geom_xpos[washer.id]
                seat = z - washer.size[1]
                # The CAD ring of the through-hole must lie on the underside of the washer.
                ring = vertices[np.abs(vertices[:, 2] - seat) < 1e-5, :2]
                radii = np.linalg.norm(ring - [x, y], axis=1)
                assert np.count_nonzero(np.abs(radii - bore) < 0.0002) >= 6
                assert washer.size[0] > bore
    finally:
        env.close()
