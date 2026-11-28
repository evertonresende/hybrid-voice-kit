"""A scripted OpenAI-compatible server for the tests, bound to loopback only.

It listens on ``127.0.0.1`` at an ephemeral port (port 0), serves in a daemon
thread, and never reaches the network. Each response mode is chosen by the test:
``ok`` answers a normal completion, an integer answers that HTTP status,
``slow`` sleeps before answering, ``bad_json`` answers a body that is not JSON,
and ``missing_field`` answers JSON without the expected field.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OK = "ok"
SLOW = "slow"
BAD_JSON = "bad_json"
MISSING_FIELD = "missing_field"

REPLY = "resposta do servidor de teste"
"""The default reply text of an ``ok`` answer."""


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        server = self.server
        server.requests.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": {name.lower(): value for name, value in self.headers.items()},
                "body": _parse(raw),
            }
        )

        mode = server.mode
        if isinstance(mode, int):
            _write(self, mode, b'{"error":"scripted"}')
            return
        if mode == SLOW:
            time.sleep(server.delay)
        if mode == BAD_JSON:
            _write(self, 200, b"this is not json")
            return
        if mode == MISSING_FIELD:
            _write(self, 200, json.dumps({"choices": []}).encode("utf-8"))
            return
        document = {"choices": [{"message": {"content": server.reply}}]}
        _write(self, 200, json.dumps(document).encode("utf-8"))

    def log_message(self, *args):
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True


def _parse(raw):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def _write(handler, status, payload):
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)
    except (BrokenPipeError, ConnectionResetError):
        pass


class FakeLlmServer:
    """A loopback fake text server, usable as a context manager."""

    def __init__(self, *, mode=OK, reply=REPLY, delay=0.5):
        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self._httpd.mode = mode
        self._httpd.reply = reply
        self._httpd.delay = delay
        self._httpd.requests = []
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self):
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def requests(self):
        return self._httpd.requests

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc_info):
        self.stop()
        return False
