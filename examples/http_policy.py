"""Run a local, stationary DeployBench HTTP policy for one session at a time."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from deploybench.policies.interface import Remote


def client():
    return Remote("http://127.0.0.1:8765/policy")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/policy":
            return self.send_error(404)
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if request["method"] not in ("reset", "act"):
            return self.send_error(400)
        result = {} if request["method"] == "reset" else {"action": None}
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.serve_forever()
