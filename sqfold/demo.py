"""Local bench page for the controller. Nothing here touches an animal."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sqfold.scenarios import list_scenarios

PAGE = Path(__file__).with_name("web") / "index.html"
HOST = "127.0.0.1"
PORT = 8765


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self._send(200, "text/html; charset=utf-8", body)
            return
        if self.path == "/api/scenarios":
            payload = json.dumps({"scenarios": list_scenarios()}).encode()
            self._send(200, "application/json", payload)
            return
        self._send(404, "text/plain; charset=utf-8", b"not found")

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"SQ-Fold bench at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
