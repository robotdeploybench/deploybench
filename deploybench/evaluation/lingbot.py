"""Translate Inspect YAM requests to LingBot's upstream WebSocket policy server."""

from time import monotonic

from deploybench.policies import InvalidCommand


class LingBot:
    """Own one model connection per episode. A timed-out socket cannot be reused."""

    def __init__(self):
        # The upstream WebsocketClientPolicy waits indefinitely and retries outside
        # the budget. Reuse its codec and protocol with one bounded attempt instead.
        from deploy.msgpack_numpy import packb, unpackb
        from websockets.sync.client import connect

        self.pack = packb
        self.unpack = unpackb
        self.connect = connect
        self.socket = None

    def close(self):
        if self.socket is not None:
            connection, self.socket = self.socket, None
            connection.close()

    def __call__(self, url, payload, timeout):
        from websockets.exceptions import ConnectionClosed

        deadline = monotonic() + timeout

        def receive():
            data = self.socket.recv(timeout=max(0, deadline - monotonic()))
            if isinstance(data, str):
                # Upstream may return the entire server traceback here.
                raise RuntimeError("LingBot server failed to process the request")
            return self.unpack(data)

        try:
            if self.socket is None:
                endpoint = url.removesuffix("/act").replace("http", "ws", 1)
                self.socket = self.connect(endpoint, open_timeout=timeout, close_timeout=1, compression=None)
                receive()  # Server metadata precedes all actions.
                self.socket.send(self.pack({"reset": True, "robo_name": "molmoact2_yam_abs"}))
                receive()
            self.socket.send(
                self.pack(
                    {
                        "task": payload["instruction"],
                        "observation.state": payload["state"],
                        **{f"observation.images.{k}": payload[f"{k}_cam"] for k in ("top", "left", "right")},
                    }
                )
            )
            result = receive()
        except (ConnectionClosed, OSError) as exc:
            self.close()
            if isinstance(exc, TimeoutError):
                raise
            raise ConnectionError("LingBot server disconnected") from None
        if not isinstance(result, dict) or "action" not in result:
            raise InvalidCommand("missing LingBot action chunk")
        return {"actions": result["action"], "control_hz": 30}
