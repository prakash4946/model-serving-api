"""Run: python3 demo.py

Starts the service on an ephemeral localhost port, exercises /health,
/predict (single, batch, invalid), runs a 200-request load test, and writes
results.json with the measured numbers.
"""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from src.load_test import SAMPLE, run_load_test
from src.server import make_server
from src.service import PredictionService


def call(base, method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def main() -> None:
    service = PredictionService()
    server = make_server(service, "127.0.0.1", 0)  # ephemeral port
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        health = call(base, "GET", "/health")
        single = call(base, "POST", "/predict", {"features": SAMPLE})
        batch = call(base, "POST", "/predict",
                     {"instances": [SAMPLE, {**SAMPLE, "support_tickets": 0,
                                             "tenure_months": 96}]})
        invalid = call(base, "POST", "/predict",
                       {"features": {"age": 12, "income_k": "lots"}})
        load = run_load_test(base, n_requests=200, concurrency=10)
    finally:
        server.shutdown()

    results = {
        "data": "synthetic training data (seeded); load test on localhost",
        "model_version": service.model.version,
        "train_accuracy_synthetic": service.model.train_accuracy,
        "health": {"status_code": health[0], "body": health[1]},
        "single_predict": {"status_code": single[0], "body": single[1],
                           "request_features": SAMPLE},
        "batch_predict": {"status_code": batch[0], "body": batch[1]},
        "invalid_request": {"status_code": invalid[0], "body": invalid[1]},
        "load_test": load,
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("health:", health)
    print("single:", single)
    print("batch:", batch[0], batch[1]["predictions"])
    print("invalid:", invalid)
    print("load test:", json.dumps(load))


if __name__ == "__main__":
    main()
