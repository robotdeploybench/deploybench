from types import SimpleNamespace

import numpy as np
import pytest

from deploybench.policies.interface import Inputs, Policy, Stay, actions


def test_detached_public_view_and_state_opt_in():
    img = np.ones((2, 3, 3), dtype=np.uint8)
    env = SimpleNamespace(
        arm_names=["arm"], action_dim=8, scene=SimpleNamespace(cameras=["top"]), render=lambda *args: img
    )
    obs = dict(
        time=0.0, tcp_pos=np.zeros((1, 3)), tcp_quat=np.array([[1.0, 0, 0, 0]]), gripper_cmd=np.array([-1.0]), secret=42
    )
    p = Policy(Stay(), Inputs(cameras=("top",), width=3, height=2))
    p.reset(env, obs)
    view = p.snapshot(obs)
    assert "secret" not in view and "secret" in Policy(Stay(), Inputs(state=True)).snapshot(obs)
    view["rgb"]["top"][:] = 0
    view["tcp_pos"][:] = 1
    assert img.all() and not obs["tcp_pos"].any()
    assert len(p.infer(view)) == 2
    with pytest.raises(ValueError, match="chunks"):
        p.act(obs)
    with pytest.raises(ValueError, match="camera"):
        Policy(Stay(), Inputs(("bad",))).reset(env, obs)


@pytest.mark.parametrize("bad", [[], [np.nan] * 8, [0] * 8, [0] * 7, [[1] * 8, [2] * 8], [[[1] * 8]]])
def test_invalid_action(bad):
    with pytest.raises(ValueError):
        actions(bad, 1, 8)


def test_normalization_and_chunk():
    a = np.array([0, 0, 1, 0.5, 0, 0, 0, -1.0])
    np.testing.assert_allclose(actions(a, 1, 8, True)[0], [0, 0, 1.5, 1, 0, 0, 0, -1])
    assert a[3] == 0.5
    assert actions(None, 1, 8) == [None]
    with pytest.raises(ValueError):
        actions([0] * 10, 1, 10, True)
    assert actions([*a, 0.0, 0.0], 1, 10)[0].shape == (10,)


def test_remote_protocol():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from deploybench.policies.interface import Remote

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"action":null}')

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            client = Remote(f"http://127.0.0.1:{http.server_port}")
            client.reset({"time": np.array(0.0)})
            assert client.act({}) is None
        finally:
            http.shutdown()
            thread.join()
    assert [x["method"] for x in seen] == ["reset", "act"]
    assert seen[0]["observation"] == {"time": 0.0}


@pytest.mark.parametrize("mode,dim", [("joint_pos", 14), ("joint_pos", 16), ("eef_delta_pose", 14)])
def test_native_policy_chunks(mode, dim):
    chunk = np.zeros((2, dim))
    chunk[0, dim // 2 - 1] = -1
    chunk[1, -1] = 1
    np.testing.assert_array_equal(actions(chunk, 2, dim, control_mode=mode), chunk)
    with pytest.raises(ValueError, match="normalized"):
        Inputs(control_mode=mode, normalized=True)
    chunk[0, dim // 2 - 1] = 2
    with pytest.raises(ValueError, match="gripper"):
        actions(chunk, 2, dim, control_mode=mode)


def test_public_api_accepts_saved_and_current_factory_names():
    from deploybench import policies, policy

    assert policy.Policy is policies.Policy
    for name in ("deploybench.policy:Stay", "deploybench.policies:Stay"):
        assert isinstance(policies.load_policy(name).client, policies.Stay)
