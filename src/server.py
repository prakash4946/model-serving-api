"""Stdlib http.server adapter (runnable anywhere, no web framework)."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .service import PredictionService


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Default listen backlog is 5; under concurrent load that queues/refuses
    # connections and shows up as ~1s tail latency. Raise it.
    request_queue_size = 128


def make_server(service: PredictionService, host: str = "127.0.0.1",
                port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _respond(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, method: str) -> None:
            payload = None
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw) if raw else None
                except json.JSONDecodeError:
                    self._respond(400, {"error": "request body is not valid JSON"})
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

        def log_message(self, *args):  # keep demo/test output clean
            pass

    return _Server((host, port), Handler)


def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    service = PredictionService()
    server = make_server(service, host, port)
    print(f"serving {service.model.version} on http://{host}:{port} "
          f"(GET /health, POST /predict, GET /schema)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
