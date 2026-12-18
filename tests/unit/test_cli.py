import pytest

from deploybench.cli import main


def test_list(capsys):
    assert main(["list"]) == 0
    assert "ArtichokeLoading-v0" in capsys.readouterr().out


def test_info_card_check(capsys):
    assert main(["info", "ArtichokeLoading-v0"]) == 0
    assert main(["card", "ArtichokeLoading-v0"]) == 0
    assert "| machine | Holes in the loading plate | 16 |" in capsys.readouterr().out
    assert main(["check", "ArtichokeLoading-v0"]) == 0


def test_versions(capsys):
    assert main(["versions"]) == 0
    assert "menagerie" in capsys.readouterr().out


def test_run_refuses_in_development_tasks_unless_development_is_given(tmp_path):
    with pytest.raises(SystemExit, match="--development"):
        main(["run", "BoxPacking-v0", "--out", str(tmp_path / "r")])
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize(
    "task, expected",
    [
        ("BoxFolding-v0", "aloha_bimanual, i2rt_yam_bimanual"),
        ("ArtichokeLoading-v0", "i2rt_yam_bimanual"),
        ("ScrewSorting-v0", "i2rt_yam_bimanual"),
        ("CamshaftTending-v0", "i2rt_yam_bimanual, franka_panda_pair_robotiq2f85, kuka_iiwa14_pair_robotiq2f85"),
        ("BoxPacking-v0", "i2rt_yam_bimanual, franka_fr3_duo_robotiq2f85, ur5e_pair_robotiq2f85"),
    ],
)
def test_info_lists_only_compatible_mounts(task, expected, capsys):
    assert main(["info", task]) == 0
    assert f"  robots (reference first): {expected}" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    "task, robot, allowed",
    [
        ("BoxFolding-v0", "ur5e_pair_robotiq2f85", "aloha_bimanual"),
        ("CamshaftTending-v0", "franka_fr3_duo_robotiq2f85", "franka_panda_pair_robotiq2f85"),
        ("ScrewSorting-v0", "franka_panda_pair_robotiq2f85", "i2rt_yam_bimanual"),
        ("ScrewSorting-v0", "franka_fr3_duo_robotiq2f85", "i2rt_yam_bimanual"),
        ("ArtichokeLoading-v0", "franka_fr3_duo_robotiq2f85", "i2rt_yam_bimanual"),
    ],
)
def test_unsupported_mount_rejected_before_scene_or_output(task, robot, allowed, tmp_path):
    from deploybench.evaluation import audit_cycle
    from deploybench.sim import watch

    out = tmp_path / "run"
    args = [task, "--robot", robot, "--out", str(out)]
    with pytest.raises(SystemExit, match=allowed):
        main(["run", *args, "--development"])
    with pytest.raises(SystemExit, match=allowed):
        watch.main(["--task", task, "--robot", robot, "--headless"])
    with pytest.raises(SystemExit, match=allowed):
        audit_cycle.main([*args, "--seconds", "1", "--hold"])
    assert not out.exists()


def test_list_does_not_load_simulation_or_inference_dependencies():
    import subprocess
    import sys

    # Use a fresh interpreter since other tests import the simulator at collection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from deploybench.cli import main
assert main(["list"]) == 0
assert not {"numpy", "mujoco", "deploybench.evaluation.experiments", "deploybench.policies.interface"}.intersection(sys.modules)
from deploybench.sim import BACKENDS
from deploybench.core.registry import registered_tasks, spec
assert all(set(spec(name).backends) <= set(BACKENDS) for name in registered_tasks())
""",
        ],
        check=True,
    )
