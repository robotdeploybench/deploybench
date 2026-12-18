"""The Artichoke preview must still notice any forbidden hit, including on the last substep."""

import math

import pytest

mj = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from deploybench.tasks.artichoke.planner import _Preview  # noqa: E402

pytestmark = pytest.mark.mujoco


@pytest.mark.parametrize(
    ("part", "other", "expect"),
    [
        ("robot/arm_pad", "art0", "ok"),
        ("art0", "robot/arm_finger", "ok"),
        ("robot/left/a_pad", "robot/left/b_pad", "ok"),
        ("robot/left/a_pad", "robot/right/b_pad", "reject"),
        ("robot/arm_pad", "machine", "depth"),
        ("robot/arm_wrist", "art0", "reject"),
        ("robot/arm_finger", "robot/other_pad", "reject"),
    ],
)
def test_preview_accumulates_transient_contacts(part, other, expect):
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body name="{other}"><geom size=".1"/></body>
        <body name="{part}" pos=".21 0 0"><freejoint/><geom size=".1"/></body>
      </worldbody>
    </mujoco>""")
    sim = _Preview(model)
    sim.overlap = 0.0
    sim.data.qvel[0] = -1.0
    sim.step(2)
    assert sim.overlap == 0.0
    sim.step(10)
    if expect == "ok":
        assert sim.overlap == 0.0
    elif expect == "depth":
        assert 0 < sim.overlap < 0.01
    else:
        assert sim.overlap == math.inf
