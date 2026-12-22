"""Stdlib http.server adapter (runnable anywhere, no web framework).

Hardening: binds to loopback by default, caps request bodies at
64 KiB, strictly validates Content-Length, rejects chunked bodies,
times out slow sockets, and returns bounded generic errors.
"""
from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .service import PredictionService

MAX_BODY_BYTES = 64 * 1024
REQUEST_TIMEOUT_SECONDS = 10
_CONTENT_LENGTH_RE = re.compile(r"^[0-9]+$")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Default listen backlog is 5; under concurrent load that queues/refuses
    # connections and shows up as ~1s tail latency. Raise it.
    request_queue_size = 128


def _reject_constant(value: str):
    # json.loads otherwise accepts NaN/Infinity, which are not JSON.
    raise ValueError(f"invalid JSON constant: {value}")


def make_server(service: PredictionService, host: str = "127.0.0.1",
                port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        # Socket timeout for reading the request / writing the response,
        # so a slow-loris client cannot pin a thread forever.
        timeout = REQUEST_TIMEOUT_SECONDS
        server_version = "model-serving-api"
        sys_version = ""

        def _respond(self, status: int, body: dict,
                     close: bool = False) -> None:
            data = json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if close:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True

        def _read_body(self) -> bytes | None:
            """Read a bounded body, or respond with an error and return None."""
            if self.headers.get("Transfer-Encoding") is not None:
                # Chunked bodies have no declared length to cap up front.
                self._respond(400, {"error": "chunked request bodies "
                                             "are not supported"}, close=True)
                return None
            lengths = self.headers.get_all("Content-Length") or []
            if len(set(lengths)) > 1:
                self._respond(400, {"error": "invalid Content-Length"},
                              close=True)
                return None
            raw_length = lengths[0].strip() if lengths else "0"
            if not _CONTENT_LENGTH_RE.match(raw_length):
                # Covers negative, non-numeric and signed values.
                self._respond(400, {"error": "invalid Content-Length"},
                              close=True)
                return None
            length = int(raw_length)
            if length > MAX_BODY_BYTES:
                # Do not read the oversized body; close the connection.
                self._respond(413, {"error": "request body too large"},
                              close=True)
                return None
            try:
                raw = self.rfile.read(length) if length else b""
            except (TimeoutError, ConnectionResetError):
                self.close_connection = True
                return None
            if len(raw) != length:
                self._respond(400, {"error": "incomplete request body"},
                              close=True)
                return None
            return raw

        def _handle(self, method: str) -> None:
            payload = None
            if method in ("POST", "PUT", "PATCH", "DELETE"):
                raw = self._read_body()
                if raw is None:
                    return
                if raw:
                    try:
                        payload = json.loads(
                            raw, parse_constant=_reject_constant)
                    except (json.JSONDecodeError, RecursionError,
                            ValueError, UnicodeDecodeError):
                        # Includes deeply nested JSON (RecursionError).
                        self._respond(
                            400, {"error": "request body is not valid JSON"})
                        return
            status, body = service.handle(method, self.path, payload)
            self._respond(status, body)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def do_PUT(self):
            self._handle("PUT")

        def do_DELETE(self):
            self._handle("DELETE")

        def do_PATCH(self):
            self._handle("PATCH")

        def log_message(self, *args):  # keep demo/test output clean
            pass

    return _Server((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve on loopback by default; pass host explicitly to expose."""
    service = PredictionService()
    server = make_server(service, host, port)
    print(f"serving {service.model.version} on http://{host}:{port} "
          f"(GET /health, POST /predict, GET /schema)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
