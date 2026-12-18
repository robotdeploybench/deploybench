"""Check the wall sequence independently of physics, including hand changes."""

import pytest

from deploybench.demonstrations.episode import DemoEpisode
from deploybench.tasks.box_folding.expert import LEFT, RIGHT, ScriptedExpert


@pytest.mark.parametrize(("seed", "first"), [(None, RIGHT), (100, LEFT), (102, RIGHT)])
def test_folding_order_keeps_holder_opposite_folder(monkeypatch, seed, first):
    expert = ScriptedExpert()
    expert.yam = True
    if seed is not None:
        expert.demo = DemoEpisode(seed, 30)
    locks = {3}
    calls = []

    def front(arm, panel, crease, yaw, offset):
        calls.append(("front", arm))
        locks.add(crease)
        yield

    def fold(panel, crease, holder, folder, side):
        assert panel == crease + 1 == (1 if folder == RIGHT else 2)
        assert side == (1 if folder == RIGHT else -1)
        calls.append(("fold", holder, folder))
        locks.add(crease)
        yield

    def place():
        calls.append(("place",))
        yield

    monkeypatch.setattr(expert, "_park", lambda *_: iter(()))
    monkeypatch.setattr(expert, "_present", lambda: True)
    monkeypatch.setattr(expert, "_locked", locks.__contains__)
    monkeypatch.setattr(expert, "_pinch_wall", front)
    monkeypatch.setattr(expert, "_hold_and_fold", fold)
    monkeypatch.setattr(expert, "_put_down", place)
    list(expert._fold_blank())
    other = 1 - first
    assert calls == [("front", other), ("fold", other, first), ("place",), ("fold", first, other), ("place",)]
