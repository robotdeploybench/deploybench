"""Tool-assisted setup of BoxFolding-v0 without a simulator: jig geometry, protocol level, stages and judge on a mock."""

import math

import numpy as np
import pytest
from test_box_folding_process import UP, MockBackend

from deploybench.models.fixtures.box_folding_jig import DEFAULTS, jig_top_z, pick_z, roller_centres, seat_z
from deploybench.models.objects.folding_box import HINGES, PANELS, WALLS
from deploybench.tasks._runner import level_config
from deploybench.tasks.box_folding.config import SIM_DT, BoxFoldingConfig
from deploybench.tasks.box_folding.process import BoxFoldingProcess, ProcessBindings
from deploybench.tasks.box_folding.protocol import PROTOCOL


def test_the_jig_follows_the_box():
    cfg = BoxFoldingConfig()
    p = cfg.jig_parameters()
    assert (p["length"], p["width"], p["wall_h"]) == (cfg.box.floor_l, cfg.box.floor_w, cfg.box.wall_h)
    # eight rollers, two beside each edge of the floor, each `clearance` outside it
    rollers = roller_centres(p)
    assert len(rollers) == 8
    for _name, x, y, axis in rollers:
        if axis == "x":
            assert abs(abs(y) - (cfg.box.floor_w / 2 + p["clearance"] + p["roller_r"])) < 1e-9
            assert abs(x) < cfg.box.floor_l / 2
        else:
            assert abs(abs(x) - (cfg.box.floor_l / 2 + p["clearance"] + p["roller_r"])) < 1e-9
            assert abs(y) < cfg.box.floor_w / 2
    # the cavity is as deep as a wall is high; the feeder presents the blank clear of the pile and above the jig
    assert jig_top_z(p) - seat_z(p) == pytest.approx(cfg.box.wall_h + cfg.box.board_t / 2)
    assert pick_z(p) > jig_top_z(p) and p["fork_gap"] >= 0.03
    # the middle of every side is open for a gripper
    assert 2 * (cfg.box.floor_l / 2 - p["roller_inset"] - p["roller_half"] - p["roller_r"]) > 0.06


def test_a_bigger_box_gets_a_bigger_jig():
    cfg = BoxFoldingConfig()
    small = cfg.jig_parameters()
    object.__setattr__(cfg, "box", type(cfg.box)(floor_l=0.22, floor_w=0.16, wall_h=0.06))
    big = cfg.jig_parameters()
    assert big["length"] == 0.22 and jig_top_z(big) - jig_top_z(small) == pytest.approx(0.015)


def test_the_protocol_has_the_jig_level_and_the_default_is_the_bare_bench():
    assert PROTOCOL["levels"] == {"jig": {"jig.enabled": True}}
    assert not BoxFoldingConfig().jig.enabled
    assert level_config("BoxFolding-v0", "jig").jig.enabled


class JigSession:
    def __init__(self, seed: int = 0) -> None:
        self.cfg = BoxFoldingConfig()
        self.cfg.jig.enabled = True
        self.cfg.blank.settle_steps = 0
        self.be = MockBackend()
        self.events: list[dict] = []
        lay = self.cfg.layout
        self.pick = (lay.feed_x, lay.feed_y, pick_z(self.cfg.jig_parameters()))
        b = ProcessBindings(
            box="fbox",
            panels=tuple("fbox" if p == "floor" else f"fbox_{p}" for p in PANELS),
            creases=tuple(f"fbox_j_{h}" for h in HINGES),
            locks=tuple(f"fbox_lock_{h}" for h in HINGES),
            blank=self.pick,
            park=(0.0, 0.0, -0.6),
            arm_of_body={"robot/left/gripper": "left"},
        )
        self.p = BoxFoldingProcess(self.cfg, self.be, b, self.events.append)
        self.p.reset(seed)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / SIM_DT)):
            self.p.physics_step()

    def move(self, x: float, y: float, z: float) -> None:
        self.be.set_body_pose("fbox", [x, y, z], UP)

    def kinds(self, kind: str) -> list[dict]:
        return [e for e in self.events if e["type"] == kind]


def test_a_blank_starts_flat_on_the_feeder_with_a_small_scatter():
    s = JigSession(seed=3)
    pos = s.be.pos["fbox"]
    j = s.cfg.jig
    assert abs(pos[0] - s.pick[0]) <= j.feed_jitter_xy and abs(pos[1] - s.pick[1]) <= j.feed_jitter_xy
    assert pos[2] == pytest.approx(s.pick[2] + s.cfg.box.board_t / 2 + 0.0005)
    assert all(0.0 <= s.be.q[f"fbox_j_{h}"] <= 0.2 for h in HINGES)  # every wall flat: no pre-creased start
    yaw = 2 * math.atan2(s.be.quat["fbox"][3], s.be.quat["fbox"][0])
    assert abs(yaw) <= math.radians(j.feed_jitter_yaw_deg) + 1e-9


def test_stages_are_reported_once_and_folded_needs_the_box_out_of_the_jig():
    s = JigSession()
    lay, box = s.cfg.layout, s.cfg.box
    seat = s.cfg.jig.base_h + box.board_t / 2
    s.run(0.2)
    assert not s.kinds("picked")
    s.move(lay.jig_x, lay.jig_y, seat + box.wall_h + 0.03)  # carried over the jig
    s.run(0.2)
    assert len(s.kinds("picked")) == 1 and not s.kinds("seated")
    s.move(lay.jig_x, lay.jig_y, seat)  # pushed down: walls up and locked
    for h in WALLS:
        s.be.set_joint_state(f"fbox_j_{h}", math.pi / 2)
    s.run(s.cfg.judge.hold_s + 1.0)
    assert len(s.kinds("seated")) == 1 and len(s.kinds("locked")) == 4
    assert not s.kinds("folded"), "an erected box still in the jig is not a folded box"
    s.move(lay.out_x, lay.out_y, box.board_t / 2)  # taken out and put on the bench
    s.run(s.cfg.judge.hold_s + 0.2)
    assert len(s.kinds("extracted")) == 1 and len(s.kinds("folded")) == 1
    assert [e["type"] for e in s.events if e["type"] in ("picked", "seated", "extracted", "folded")] == [
        "picked",
        "seated",
        "extracted",
        "folded",
    ]


def test_the_next_blank_comes_after_the_feed_time_not_the_operator_turnover():
    s = JigSession()
    lay, box = s.cfg.layout, s.cfg.box
    for h in WALLS:
        s.be.set_joint_state(f"fbox_j_{h}", math.pi / 2)
    s.move(lay.jig_x, lay.jig_y, s.cfg.jig.base_h + box.board_t / 2)
    s.run(0.2)
    s.move(lay.out_x, lay.out_y, box.board_t / 2)
    s.run(s.cfg.judge.hold_s + s.cfg.judge.remove_s + 0.2)
    removed = s.kinds("blank_removed")[0]["t"]
    s.run(s.cfg.jig.feed_s + 0.2)
    new = s.kinds("blank_new")
    assert len(new) == 2 and new[1]["t"] == pytest.approx(removed + s.cfg.jig.feed_s)
    assert s.cfg.jig.feed_s < s.cfg.blank.gap_s
    assert np.allclose(s.be.pos["fbox"][:2], s.pick[:2], atol=s.cfg.jig.feed_jitter_xy)


def test_the_bare_bench_ignores_the_jig():
    assert set(DEFAULTS) >= {"clearance", "roller_r", "base_h"}
    cfg = BoxFoldingConfig()
    be, events = MockBackend(), []
    b = ProcessBindings(
        box="fbox",
        panels=tuple("fbox" if p == "floor" else f"fbox_{p}" for p in PANELS),
        creases=tuple(f"fbox_j_{h}" for h in HINGES),
        locks=tuple(f"fbox_lock_{h}" for h in HINGES),
        blank=(0.0, -0.17, 0.0),
        park=(0.0, 0.0, -0.6),
        arm_of_body={},
    )
    cfg.blank.settle_steps = 0
    p = BoxFoldingProcess(cfg, be, b, events.append)
    p.reset(0)
    be.set_body_pose("fbox", [cfg.layout.jig_x, cfg.layout.jig_y, cfg.box.board_t / 2], UP)  # where the jig would be
    for h in WALLS:
        be.set_joint_state(f"fbox_j_{h}", math.pi / 2)
    for _ in range(round((cfg.judge.hold_s + 0.3) / SIM_DT)):
        p.physics_step()
    kinds = [e["type"] for e in events]
    assert "folded" in kinds and not {"picked", "seated", "extracted"} & set(kinds)


def test_what_is_drawn_stays_with_what_collides(tmp_path):
    """Every drawn vertex of the jig and the feeder lies within 5 mm of a collision shape: the look adds no solid
    volume a gripper could pass through, and hides none."""
    import re

    from deploybench.models.fixtures.box_folding_jig import jig_mjcf

    cfg = BoxFoldingConfig()
    xml = jig_mjcf(tmp_path, cfg.jig_parameters()).read_text()
    for body in ("jig", "feeder"):
        block = xml[xml.index(f'<body name="{body}"') :].split("</body>")[0]
        boxes = []
        for size, pos in re.findall(r'type="box" size="([^"]+)" pos="([^"]+)"', block):
            half, centre = np.array(size.split(), float), np.array(pos.split(), float)
            boxes.append((centre - half, centre + half))
        for radius, fromto in re.findall(r'type="capsule" size="([^"]+)" fromto="([^"]+)"', block):
            ends = np.array(fromto.split(), float).reshape(2, 3)
            boxes.append((ends.min(axis=0) - float(radius), ends.max(axis=0) + float(radius)))
        lo, hi = np.array([b[0] for b in boxes]), np.array([b[1] for b in boxes])
        meshes = re.findall(r'type="mesh" mesh="([^"]+)"', block)
        assert len(meshes) >= 5 and len(boxes) >= 10
        for key in meshes:
            verts = np.array(
                [
                    line.split()[1:]
                    for line in (tmp_path / f"{key}.obj").read_text().splitlines()
                    if line.startswith("v ")
                ],
                float,
            )
            gap = np.maximum(np.maximum(lo[None] - verts[:, None], verts[:, None] - hi[None]), 0.0)
            far = np.linalg.norm(gap, axis=2).min(axis=1)
            assert far.max() <= 0.005, (key, float(far.max()))


def test_the_jig_cannot_be_bypassed_by_folding_directly_on_the_bench():
    s = JigSession()
    for h in WALLS:
        s.be.set_joint_state(f"fbox_j_{h}", math.pi / 2)
    s.move(s.cfg.layout.out_x, s.cfg.layout.out_y, s.cfg.box.board_t / 2)
    s.run(s.cfg.judge.hold_s + s.cfg.judge.remove_s + 0.2)
    assert s.kinds("picked") and not s.kinds("seated")
    assert not s.kinds("extracted") and not s.kinds("folded") and s.p.active


def test_side_roller_stagger_is_applied_to_both_brackets_and_contact(tmp_path):
    import xml.etree.ElementTree as ET

    from deploybench.models.fixtures.box_folding_jig import jig_mjcf

    p = BoxFoldingConfig().jig_parameters()
    root = ET.parse(jig_mjcf(tmp_path, p))
    for name, _, _, axis in roller_centres(p):
        roller = root.find(f".//geom[@name='roller_{name}']")
        expected = jig_top_z(p) - p["roller_r"] - (p["side_drop"] if axis == "y" else 0.0)
        assert np.allclose(np.fromstring(roller.attrib["fromto"], sep=" ")[2::3], expected)
        post = root.find(f".//geom[@name='post_{name}']")
        assert float(post.attrib["pos"].split()[-1]) + float(post.attrib["size"].split()[-1]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="clear the base"):
        jig_mjcf(tmp_path, p | {"side_drop": p["wall_h"]})


def test_seating_requires_centered_floor_and_locked_walls():
    s = JigSession()
    lay, box = s.cfg.layout, s.cfg.box
    seat = s.cfg.jig.base_h + box.board_t / 2
    s.move(lay.jig_x, lay.jig_y, seat)
    s.run(0.1)
    assert not s.kinds("seated")
    for h in WALLS:
        s.be.set_joint_state(f"fbox_j_{h}", math.pi / 2)
    s.move(lay.jig_x + box.floor_l / 3, lay.jig_y, seat)
    s.run(0.1)
    assert not s.kinds("seated")
    s.move(lay.jig_x, lay.jig_y, seat)
    s.run(0.1)
    assert len(s.kinds("seated")) == 1
