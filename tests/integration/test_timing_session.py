import json

import pytest

from deploybench.cli import main, verify_run
from deploybench.core.results import read_run

pytestmark = pytest.mark.mujoco


def test_detached_coupled_and_charged_sessions(tmp_path):
    for mode in ("latency_charged", "latency_coupled"):
        out = tmp_path / mode
        assert (
            main(
                [
                    "run",
                    "BoxPacking-v0",
                    "--development",
                    "--seconds",
                    "0.4",
                    "--policy",
                    "deploybench.policies.interface:Stay",
                    "--latency",
                    mode,
                    "--delay-ms",
                    "100",
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        assert verify_run(out) == (True, [])
        m, e, s = read_run(out)
        clock = s["timing"]
        assert m["controller"]["config"]["inputs"]["state"] is False
        assert clock["operational_s"] == pytest.approx(0.8 if mode == "latency_charged" else 0.4)
        assert clock["waiting_ticks"] == (0 if mode == "latency_charged" else 4)
        assert e[-1]["steps"] == 8
    with pytest.raises(SystemExit, match="latency_mode"):
        main(["aggregate", str(tmp_path / "latency_charged"), str(tmp_path / "latency_coupled")])
    m["protocol"]["latency_mode"] = "paused_world"
    (out / "manifest.json").write_text(json.dumps(m))
    assert not verify_run(out)[0]


def test_remote_async_queries_receive_detached_observations(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from deploybench.core.timing import Timing
    from deploybench.policies.interface import Policy, Remote
    from deploybench.tasks.box_packing.session import run_session

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}" if seen[-1]["method"] == "reset" else b'{"action":null}')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            controller = Policy(Remote(f"http://127.0.0.1:{server.server_port}"), identity="remote-hold")
            run_session(
                tmp_path,
                seconds=0.3,
                seed=0,
                controller=controller,
                timing=Timing("latency_coupled", asynchronous=True),
            )
        finally:
            server.shutdown()
            thread.join()
    assert verify_run(tmp_path) == (True, [])
    manifest, _, summary = read_run(tmp_path)
    assert "127.0.0.1" not in json.dumps(manifest)
    assert seen[0]["method"] == "reset"
    assert all(
        set(x["observation"]) == {"time", "robot_qpos", "robot_qpos_cmd", "tcp_pos", "tcp_quat", "gripper_cmd"}
        for x in seen
    )
    clock = summary["timing"]
    assert clock["queries"] == len(seen) - 1 > 0
    assert clock["applied"] + clock["unapplied"] == clock["queries"]
    assert clock["waiting_ticks"] >= 1
    assert clock["charged_s"] == 0 and clock["operational_s"] == pytest.approx(0.3)
