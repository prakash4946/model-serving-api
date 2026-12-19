import json
import threading
import unittest
import urllib.request

from src.load_test import SAMPLE
from src.server import make_server
from src.service import MAX_BATCH, PredictionService


class TestServiceLogic(unittest.TestCase):
    """Handler-logic tests: no sockets needed."""

    def setUp(self):
        self.service = PredictionService()

    def test_health(self):
        status, body = self.service.handle("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_single_predict(self):
        status, body = self.service.handle("POST", "/predict", {"features": SAMPLE})
        self.assertEqual(status, 200)
        self.assertTrue(0.0 <= body["churn_probability"] <= 1.0)
        self.assertIn(body["prediction"], (0, 1))

    def test_batch_predict_and_limit(self):
        status, body = self.service.handle(
            "POST", "/predict", {"instances": [SAMPLE, SAMPLE]})
        self.assertEqual((status, body["count"]), (200, 2))
        status, _ = self.service.handle(
            "POST", "/predict", {"instances": [SAMPLE] * (MAX_BATCH + 1)})
        self.assertEqual(status, 400)

    def test_validation_errors_are_detailed(self):
        status, body = self.service.handle(
            "POST", "/predict", {"features": {"age": 12, "bogus": 1}})
        self.assertEqual(status, 400)
        details = " ".join(body["details"])
        self.assertIn("outside accepted range", details)
        self.assertIn("unknown feature: bogus", details)
        self.assertIn("missing feature: income_k", details)

    def test_batch_reports_failing_instance_index(self):
        status, body = self.service.handle(
            "POST", "/predict", {"instances": [SAMPLE, {"age": 30}]})
        self.assertEqual(status, 400)
        self.assertIn("1", body["instance_errors"])

    def test_404_and_405(self):
        self.assertEqual(self.service.handle("GET", "/nope")[0], 404)
        self.assertEqual(self.service.handle("GET", "/predict")[0], 405)
        self.assertEqual(self.service.handle("POST", "/health", {})[0], 405)

    def test_bool_is_not_a_number(self):
        bad = {**SAMPLE, "age": True}
        status, _ = self.service.handle("POST", "/predict", {"features": bad})
        self.assertEqual(status, 400)


class TestHttpIntegration(unittest.TestCase):
    """One real round-trip over localhost (ephemeral port)."""

    def test_health_and_predict_over_http(self):
        server = make_server(PredictionService(), "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            with urllib.request.urlopen(base + "/health", timeout=5) as resp:
                self.assertEqual(json.loads(resp.read())["status"], "ok")
            req = urllib.request.Request(
                base + "/predict", method="POST",
                data=json.dumps({"features": SAMPLE}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read())
            self.assertIn("churn_probability", body)
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
