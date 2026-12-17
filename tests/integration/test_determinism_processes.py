"""Determinism across separate processes.

Every check runs in fresh Python processes (``_determinism_worker.py``) with different ``PYTHONHASHSEED`` values, so
set/dict ordering, import order and allocator addresses cannot hide behind a shared interpreter.

**Tolerance: none.** On one machine (same CPU, MuJoCo, NumPy, Python) the claim is bit-for-bit equality, and the tests
assert exactly that:

- RTB-2.6.1: after ``reset(seed)`` the hashes of qpos, qvel, qacc, warm start, ctrl, forces, the edited model fields,
  the process state (RNG included) and the observation are equal across processes;
- RTB-2.6.2: the same actions replayed open loop after ``reset(seed)`` give equal per-step hashes of qpos, qvel and
  the observation, equal events and equal final qpos and qvel, with and without offscreen rendering (rendering reads
  the state and must not change it); two rendering processes produce frames equal to within
  one or two grey levels on a vanishing fraction of pixels (see the constants below; the renderer, not the physics).

Not claimed: equality across machines, CPU architectures or library versions (floating-point results may differ in the
last bits there; the project-wide check across machines is RTB-1.8.2).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from _state_probe import TASKS  # noqa: E402

pytestmark = [pytest.mark.mujoco]
WORKER = Path(__file__).parent / "_determinism_worker.py"
SEEDS = (0, 7)
REPLAY_STEPS = 500  # 25 s of simulated time at 20 Hz control
IMAGE_MAX_LEVEL_DIFF = 2  # grey levels (of 255) between frames of the same state from two processes
IMAGE_MAX_PIXEL_FRACTION = 1e-3  # fraction of pixels allowed to differ at all


def _run(args: list[str], hash_seed: int) -> None:
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "MUJOCO_GL": "egl"}
    # deploybench must resolve to the tree under test even if another checkout is installed
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parents[2]), env.get("PYTHONPATH", "")])
    timeout = (
        int(os.environ.get("DEPLOYBENCH_RENDER_TIMEOUT", "300")) if args[0] == "replay" and args[-1] == "1" else 300
    )
    done = subprocess.run(
        [sys.executable, str(WORKER), *args], env=env, capture_output=True, text=True, timeout=timeout
    )
    assert done.returncode == 0, done.stderr[-2000:]


def _initial(task: str, seed: int, out: Path, hash_seed: int) -> dict:
    _run(["initial", task, str(seed), str(out)], hash_seed)
    return json.loads(out.read_text())


@pytest.mark.slow
@pytest.mark.parametrize("task", sorted(TASKS))
def test_initial_state_is_identical_across_processes(task, tmp_path):
    seen = {}
    for seed in SEEDS:
        a = _initial(task, seed, tmp_path / f"a{seed}.json", hash_seed=1)
        b = _initial(task, seed, tmp_path / f"b{seed}.json", hash_seed=12345)
        assert a["pid"] != b["pid"]
        for key in ("reset_state", "reset_obs", "reset_events"):
            assert a[key] == b[key], key
        seen[seed] = a
    # the digests are not constant: the seed selects the scene
    assert seen[SEEDS[0]]["reset_state"]["data"]["qpos"] != seen[SEEDS[1]]["reset_state"]["data"]["qpos"]


@pytest.fixture(scope="module", params=sorted(TASKS), ids=lambda t: t.split("-")[0])
def recorded(request, tmp_path_factory):
    """The scripted expert's actions for 25 s on seed 7, recorded once in its own process."""
    task = request.param
    d = tmp_path_factory.mktemp(task.split("-")[0])
    actions = d / "actions.npy"
    _run(["record", task, "7", str(REPLAY_STEPS), str(actions), str(d / "rec.json")], hash_seed=0)
    rec = json.loads((d / "rec.json").read_text())
    return task, d, actions, rec


@pytest.mark.slow
def test_replayed_actions_give_identical_trajectories_across_processes(recorded):
    task, d, actions, rec = recorded
    assert rec["events"], "the recorded session must contain events, or the replay checks little"
    runs = {}
    for name, render, hash_seed in (("plain1", 0, 1), ("plain2", 0, 99), ("render1", 1, 7), ("render2", 1, 4242)):
        out = d / f"{name}.json"
        _run(["replay", task, "7", str(actions), str(out), str(render)], hash_seed)
        runs[name] = (json.loads(out.read_text()), np.load(str(out) + ".npz"))
    ref, ref_npz = runs["plain1"]
    assert len(ref["chain"]) == REPLAY_STEPS
    assert ref["events"] == rec["events"]  # replaying the recorded actions reproduces the recorded session
    for name, (run, npz) in runs.items():
        assert run["pid"] != ref["pid"] or name == "plain1"
        assert run["reset_state"] == ref["reset_state"], name
        first_bad = next((i for i, (x, y) in enumerate(zip(run["chain"], ref["chain"], strict=True)) if x != y), None)
        assert first_bad is None, f"{name}: first differing control step {first_bad}"
        assert run["events"] == ref["events"], name
        assert run["final_state"] == ref["final_state"], name
        np.testing.assert_array_equal(npz["qpos"], ref_npz["qpos"])
        np.testing.assert_array_equal(npz["qvel"], ref_npz["qvel"])
    # Frames: the physics state above is bit-identical, but the software rasteriser (EGL) is not exactly repeatable
    # even for one state in one process (measured: about 1 frame in 250 differs by one pixel by one grey level).
    f1, f2 = (runs[n][1]["frames"].astype(int) for n in ("render1", "render2"))
    assert f1.shape == f2.shape and len(f1) == runs["render1"][0]["n_frames"] > 0
    assert np.abs(f1 - f2).max() <= IMAGE_MAX_LEVEL_DIFF
    assert (np.abs(f1 - f2).sum(-1) > 0).mean() < IMAGE_MAX_PIXEL_FRACTION
