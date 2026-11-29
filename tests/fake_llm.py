"""A scripted OpenAI-compatible server for the tests, bound to loopback only.

It listens on ``127.0.0.1`` at an ephemeral port (port 0), serves in a daemon
thread, and never reaches the network. Each response mode is chosen by the test:
``ok`` answers a normal completion, an integer answers that HTTP status,
``slow`` waits before answering, ``bad_json`` answers a body that is not JSON,
``missing_field`` answers JSON without the expected field, ``garbage`` writes
bytes that are not an HTTP response, and an integer mode with ``redirect_to``
answers that status with a ``Location`` header.

``echo_auth`` makes the failing answers carry the ``Authorization`` header back
in the body, so a test can prove that a client which started reading the error
body would be caught leaking the key. ``stop`` interrupts a waiting handler, so
a ``slow`` mode with a long delay does not slow the suite down.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OK = "ok"
SLOW = "slow"
BAD_JSON = "bad_json"
MISSING_FIELD = "missing_field"
GARBAGE = "garbage"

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
        authorization = self.headers.get("Authorization", "")
        if isinstance(mode, int):
            if server.redirect_to is not None:
                _write(self, mode, b"", location=server.redirect_to)
            else:
                _write(self, mode, _error_payload(server, authorization))
            return
        if mode == GARBAGE:
            self.close_connection = True
            self.wfile.write(b"GARBAGE NOT HTTP\r\n\r\n")
            self.wfile.flush()
            return
        if mode == SLOW and server.stop_event.wait(server.delay):
            return
        if mode == BAD_JSON:
            payload = b"this is not json"
            if server.echo_auth:
                payload += b" " + authorization.encode("utf-8", "replace")
            _write(self, 200, payload)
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


def _error_payload(server, authorization):
    if server.echo_auth:
        return json.dumps({"error": authorization}).encode("utf-8")
    return b'{"error":"scripted"}'


def _write(handler, status, payload, location=None):
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        if location is not None:
            handler.send_header("Location", location)
        handler.end_headers()
        handler.wfile.write(payload)
    except (BrokenPipeError, ConnectionResetError):
        pass


class FakeLlmServer:
    """A loopback fake text server, usable as a context manager."""

    def __init__(
        self,
        *,
        mode=OK,
        reply=REPLY,
        delay=0.5,
        redirect_to=None,
        echo_auth=False,
    ):
        self._httpd = _Server(("127.0.0.1", 0), _Handler)
        self._httpd.mode = mode
        self._httpd.reply = reply
        self._httpd.delay = delay
        self._httpd.redirect_to = redirect_to
        self._httpd.echo_auth = echo_auth
        self._httpd.requests = []
        self._stop_event = threading.Event()
        self._httpd.stop_event = self._stop_event
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )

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
        self._stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc_info):
        self.stop()
        return False


def serve(seconds=None, ready_file=None):
    """Run the fake server as a process, for the Colab script of T23a.

    ``ready_file`` receives the base URL once the server is listening, so a
    shell script can read it without parsing the log. ``seconds`` bounds the
    process, so a measurement script can leave it running for its own length and
    not leak it. It prints the URL and answers ``ok`` to every request.
    """
    server = FakeLlmServer().start()
    print(server.url, flush=True)
    if ready_file is not None:
        with open(ready_file, "w", encoding="utf-8") as handle:
            handle.write(server.url + "\n")
    try:
        if seconds is None:
            server._thread.join()
        else:
            server._thread.join(timeout=seconds)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return server.url


def _main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fake_llm.py", description="Run the loopback fake text server as a process."
    )
    parser.add_argument(
        "--seconds", type=float, default=None, help="stop after this long; default is forever"
    )
    parser.add_argument(
        "--ready-file", default=None, help="file that receives the base URL when listening"
    )
    args = parser.parse_args(argv)
    serve(seconds=args.seconds, ready_file=args.ready_file)


if __name__ == "__main__":
    _main()
