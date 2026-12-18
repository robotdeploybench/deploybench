"""A visual condition must neither alter physics nor consume the task RNG."""

from contextlib import closing
from copy import copy

import numpy as np
import pytest

from deploybench.core.registry import build
from deploybench.tasks.common.assets.appearance import LIGHTS, PALETTES, Appearance

pytestmark = pytest.mark.mujoco
pytest.importorskip("mujoco")


@pytest.mark.parametrize("task", ["BoxPacking-v0", "BoxFolding-v0", "CamshaftTending-v0", "ScrewSorting-v0"])
def test_visual_replay(task):
    options = Appearance("dark", "warm", 42, jitter_cameras=True, tint_objects=True)
    with closing(build(task)) as base, closing(build(task, appearance=options)) as variant:
        base.reset(0)
        variant.reset(0)
        a, b = base.sim.model, variant.sim.model
        assert not np.array_equal(a.light_diffuse, b.light_diffuse)
        assert not np.array_equal(a.mat_rgba, b.mat_rgba)
        assert not np.array_equal(a.cam_pos, b.cam_pos)
        assert np.array_equal(a.cam_pos[a.cam_bodyid != 0], b.cam_pos[b.cam_bodyid != 0])
        for key in ("geom_size", "geom_pos", "geom_friction", "body_mass", "geom_contype", "geom_conaffinity"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        replay = copy(a)
        options.apply(replay)
        for key in ("tex_data", "mat_rgba", "light_diffuse", "cam_pos"):
            np.testing.assert_array_equal(getattr(replay, key), getattr(b, key))
        for _ in range(6):
            action = base.hold_action()
            _, r, done, _, info = base.step(action)
            _, other, ended, _, details = variant.step(action)
            assert (r, done, info["events"]) == (other, ended, details["events"])
            np.testing.assert_array_equal(base.sim.data.qpos, variant.sim.data.qpos)
            np.testing.assert_array_equal(base.sim.data.qvel, variant.sim.data.qvel)


def test_distinct_presets_and_identity():
    with closing(build("BoxPacking-v0")) as env:
        m = env.sim.model
        conditions = set()
        for style in PALETTES:
            for light in LIGHTS:
                model = copy(m)
                Appearance(style, light).apply(model)
                conditions.add(
                    (hash(model.tex_data.tobytes()), model.mat_rgba.tobytes(), model.light_diffuse.tobytes())
                )
                if (style, light) == ("original", "neutral"):
                    for key in ("tex_data", "mat_rgba", "mat_specular", "cam_pos", "light_diffuse"):
                        np.testing.assert_array_equal(getattr(model, key), getattr(m, key))
        assert len(conditions) == 18
