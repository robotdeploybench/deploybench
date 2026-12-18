import json

import pytest

from deploybench.demonstrations import merge


def _shard(root, start, count, **config):
    folder = root / "box_packing"
    folder.mkdir(parents=True)
    run = dict(command="collect", fps=30, seed_start=start, seed_stop=start + count, target_hours=1, **config)
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "summary.json").write_text(json.dumps(dict(run, cameras={"top": "top"}, physics_dt=0.005)))
    rows = [dict(seed=start + i, frames=30, successes=i % 2, attempts=1, episode_index=i) for i in range(count)]
    (folder / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


@pytest.fixture
def joined(monkeypatch):
    calls = []
    monkeypatch.setattr(merge, "join", lambda roots, final, records, cameras: calls.append((roots, records)))
    return calls


def test_orders_shards_and_accepts_cuda_builds_of_one_release(tmp_path, joined):
    a = _shard(tmp_path / "a", 100, 2, solver_warp="1.20.0")
    b = _shard(tmp_path / "b", 102, 3, solver_warp="1.20.0+cu12")
    merge.merge("box_packing", [b, a], tmp_path / "out")
    roots, records = joined[0]
    assert roots == [a / "box_packing", b / "box_packing"]
    assert [(r["seed"], r["episode_index"]) for r in records] == [(100 + i, i) for i in range(5)]
    summary = json.loads((tmp_path / "out/box_packing/summary.json").read_text())
    assert (summary["episodes"], summary["frames"], summary["successes"]) == (5, 150, 2)
    assert (summary["seed_start"], summary["seed_stop"], summary["target_hours"]) == (100, 105, 2)


@pytest.mark.parametrize(
    ("start", "config", "message"),
    [
        (103, {}, "gap"),
        (101, {}, "gap"),
        (102, {"solver_warp": "1.21.0"}, "Different code"),
        (102, {"source_sha256": "other"}, "Different code"),
        (102, {"robot": "ur5e_pair_robotiq2f85"}, "Different code"),
    ],
)
def test_rejects_incompatible_shards(tmp_path, joined, start, config, message):
    base = dict(solver_warp="1.20.0", source_sha256="one")
    shards = [_shard(tmp_path / "a", 100, 2, **base), _shard(tmp_path / "b", start, 2, **(base | config))]
    with pytest.raises(ValueError, match=message):
        merge.merge("box_packing", shards, tmp_path / "out")
    assert not joined and not (tmp_path / "out").exists()
