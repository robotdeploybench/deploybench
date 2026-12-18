"""Exercise the real worker pipe with a tiny stand-in for the upstream library."""

import json
import sys

import numpy as np
import pytest

from deploybench.cli import main
from deploybench.policies import CHECKPOINTS, session
from deploybench.policies.lingbot import CHECKPOINT, REVISION
from deploybench.runtimes.workers.lingbot import metadata


def test_local_plan(capsys):
    pytest.importorskip("yaml")
    names = ["molmoact2", "pi05", "groot", "lingbot"]
    assert main(["eval", *names, "--dry-run"]) == 0
    plans = json.loads(capsys.readouterr().out)
    assert [p["cmd"] for p in plans] == names
    for plan in plans:
        source = CHECKPOINTS[plan["cmd"]]
        assert plan["checkpoint"] == source["checkpoint"]
        assert plan.get("revision") == source.get("revision")
    assert plans[1]["checkpoint"] == "wz7in/pi05_base"
    assert plans[3]["checkpoint"] == "robbyant/lingbot-vla-v2-6b"


@pytest.mark.parametrize("managed", [False, True])
def test_lingbot_worker(tmp_path, monkeypatch, managed):
    root = tmp_path
    (root / "deploy").mkdir()
    (root / "deploy/__init__.py").touch()
    for filename in metadata(CHECKPOINTS["lingbot"]["robot_config"]):
        file = root / filename
        file.parent.mkdir(exist_ok=True, parents=True)
        file.touch()
    weights = root / REVISION
    weights.mkdir()
    (weights / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "model.safetensors"}}))
    (weights / "model.safetensors").write_text("base")
    (root / "huggingface_hub.py").write_text("""
import os
from pathlib import Path

def snapshot_download(repo, revision, allow_patterns):
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    root = Path(__file__).parent
    if repo == "robbyant/lingbot-vla-v2-6b":
        assert "*.safetensors" in allow_patterns
        return root / revision
    assert "*.safetensors" not in allow_patterns
    return root
""")
    (root / "deploy/lingbot_vla_v2_policy.py").write_text("""
from pathlib import Path
import numpy as np

def set_seed_everywhere(seed):
    global current
    current = seed

class LingbotVLAv2Server:
    def __init__(self, path, use_length, chunk_ret):
        assert use_length == 30 and chunk_ret
        assert (Path(path) / 'model.safetensors').read_text() == 'base'
        assert (Path(path).parents[2] / 'lingbotvla_cli.yaml').is_file()
        from types import SimpleNamespace
        self.vla = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))
        self.n = 0

    def reset(self, robot):
        assert Path(f'configs/robot_configs/{robot}.yaml').is_file()
        assert Path(f'assets/norm_stats/{robot}.json').is_file()
        assert current == 7 + self.n
        self.n += 1

    def infer(self, obs):
        assert obs['task'] == 'pack'
        assert obs['observation.state'].shape == (14,)
        for i, key in enumerate(('top', 'left', 'right')):
            assert obs['observation.images.' + key] == i
        return {'action': np.zeros((30, 14))}
""")
    seeds = []

    def simulate(args, create):
        ctrl = create(args, None, None)
        assert ctrl.version == REVISION and ctrl.weights == CHECKPOINT
        images = {f"video.{role}": i for i, role in enumerate(("overhead", "wrist_l", "wrist_r"))}
        rows = ctrl.unpack_actions(ctrl.model.predict(images, np.zeros(14), ctrl.prompt))
        assert rows.shape == (20, 14)
        assert (rows[:, [6, 13]] == 1).all()
        seeds.append(args.seed)

    monkeypatch.setattr(session, "run_session", simulate)
    if managed:
        from deploybench.policies.lingbot import runner

        def cached_runtime(name, offline, *, source_override, install_python):
            assert (name, offline, source_override, install_python) == ("lingbot", True, None, True)
            return sys.executable, root

        monkeypatch.delenv("LINGBOT_PYTHON", raising=False)
        monkeypatch.delenv("LINGBOT_ROOT", raising=False)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(runner, "ensure_runtime", cached_runtime)
    else:
        monkeypatch.setenv("LINGBOT_PYTHON", sys.executable)
        monkeypatch.setenv("LINGBOT_ROOT", str(root))
    assert (
        main(
            [
                "lingbot",
                "--offline",
                "--prompt",
                "pack",
                "--out",
                str(root),
                "--seed",
                "7",
                "--seconds",
                "1",
                "--episodes",
                "2",
            ]
        )
        == 0
    )
    assert seeds == [7, 8]
