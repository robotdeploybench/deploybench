import numpy as np

from deploybench.tasks.common.demos import DemoRecorder


class _Env:
    class scene:
        cameras = ("cam",)

    def hold_action(self):
        return np.zeros(8)


class _Controller:
    kind = "scripted"
    state = "x"

    def reset(self, env, obs):
        pass

    def act(self, obs):
        return None

    def annotate(self):
        return {"arm_state": ["gate"]}


def test_recorder_separates_proprio_from_privileged_state(tmp_path):
    recorder = DemoRecorder(_Controller(), tmp_path)
    obs = {"time": 0.0, "robot_qpos": np.zeros(6), "artichoke_pos": np.zeros((3, 3))}
    recorder.reset(_Env(), obs)
    assert recorder.act(obs) is None
    recorder.act(obs)
    data = np.load(recorder.save())
    assert set(data.files) == {
        "action",
        "action_held",
        "time",
        "proprio/robot_qpos",
        "privileged/artichoke_pos",
        "expert/arm_state",
    }
    assert data["action"].shape == (2, 8) and data["action"].dtype == np.float64  # exact: a replay feeds it back
    assert data["action_held"].tolist() == [True, True]  # the controller returned None both times
    assert recorder.card.kind == "scripted" and recorder.state == "x"
