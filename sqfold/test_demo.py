"""The bench page must answer the HEAD probe browsers send before GET."""

from __future__ import annotations

import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from sqfold.demo import Handler


class HeadProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_head_matches_get_headers_without_a_body(self) -> None:
        head = urllib.request.Request(self.base + "/", method="HEAD")
        with urllib.request.urlopen(head) as response:
            self.assertEqual(response.status, 200)
            length = int(response.headers["Content-Length"])
            self.assertGreater(length, 0)
            self.assertEqual(response.read(), b"")
        with urllib.request.urlopen(self.base + "/") as response:
            body = response.read()
            self.assertEqual(response.status, 200)
            self.assertEqual(len(body), length)
            self.assertIn(b"SQ-Fold bench", body)


if __name__ == "__main__":
    unittest.main()
