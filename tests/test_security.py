import inspect
import json
import socket
import threading
import unittest

from src.load_test import SAMPLE
from src.server import MAX_BODY_BYTES, make_server, serve
from src.service import PredictionService


def _raw_request(port: int, request: bytes) -> tuple[int, dict]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(request)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            data = b"".join(chunks)
            head, _, body = data.partition(b"\r\n\r\n")
            if b"\r\n\r\n" in data:
                for line in head.split(b"\r\n")[1:]:
                    if line.lower().startswith(b"content-length:"):
                        if len(body) >= int(line.split(b":", 1)[1]):
                            break
                else:
                    continue
                break
    data = b"".join(chunks)
    status = int(data.split(b" ", 2)[1])
    body = data.partition(b"\r\n\r\n")[2]
    return status, json.loads(body) if body else {}


class TestBindDefaults(unittest.TestCase):
    def test_serve_defaults_to_loopback(self):
        self.assertEqual(inspect.signature(serve).parameters["host"].default,
                         "127.0.0.1")
        self.assertEqual(
            inspect.signature(make_server).parameters["host"].default,
            "127.0.0.1")


class TestBoundedErrors(unittest.TestCase):
    def setUp(self):
        self.service = PredictionService()

    def test_unknown_path_not_echoed(self):
        status, body = self.service.handle("GET", "/" + "x" * 500)
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "unknown path")
        self.assertNotIn("xxxx", json.dumps(body))

    def test_unknown_feature_errors_capped(self):
        features = {**SAMPLE, **{f"bogus{i}": 1 for i in range(50)}}
        status, body = self.service.handle("POST", "/predict",
                                           {"features": features})
        self.assertEqual(status, 400)
        self.assertLessEqual(len(body["details"]), 7)
        self.assertTrue(any("more unknown features" in d
                            for d in body["details"]))

    def test_huge_and_nonfinite_values_rejected_without_echo(self):
        for bad in (10 ** 5000, float("nan"), float("inf")):
            status, body = self.service.handle(
                "POST", "/predict", {"features": {**SAMPLE, "age": bad}})
            self.assertEqual(status, 400)
            self.assertLess(len(json.dumps(body)), 1000)


class TestHttpHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(PredictionService(), "127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _post(self, headers: bytes, body: bytes = b"") -> tuple[int, dict]:
        return _raw_request(
            self.port,
            b"POST /predict HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\n" + headers + b"\r\n" + body)

    def test_negative_content_length_rejected(self):
        status, _ = self._post(b"Content-Length: -5\r\n")
        self.assertEqual(status, 400)

    def test_non_numeric_content_length_rejected(self):
        status, _ = self._post(b"Content-Length: abc\r\n")
        self.assertEqual(status, 400)

    def test_oversized_body_rejected_413(self):
        status, body = self._post(
            f"Content-Length: {MAX_BODY_BYTES + 1}\r\n".encode())
        self.assertEqual(status, 413)
        self.assertEqual(body["error"], "request body too large")

    def test_chunked_body_rejected(self):
        status, _ = self._post(b"Transfer-Encoding: chunked\r\n",
                               b"2\r\n{}\r\n0\r\n\r\n")
        self.assertEqual(status, 400)

    def test_deeply_nested_json_rejected_not_crash(self):
        body = b'{"features": ' + b"[" * 5000 + b"]" * 5000 + b"}"
        status, _ = self._post(
            f"Content-Length: {len(body)}\r\n".encode(), body)
        self.assertEqual(status, 400)

    def test_nan_constant_rejected(self):
        body = json.dumps({"features": SAMPLE}).replace(
            str(SAMPLE["age"]), "NaN").encode()
        status, _ = self._post(
            f"Content-Length: {len(body)}\r\n".encode(), body)
        self.assertEqual(status, 400)

    def test_valid_request_still_works(self):
        body = json.dumps({"features": SAMPLE}).encode()
        status, payload = self._post(
            f"Content-Length: {len(body)}\r\n".encode(), body)
        self.assertEqual(status, 200)
        self.assertIn("churn_probability", payload)


if __name__ == "__main__":
    unittest.main()
