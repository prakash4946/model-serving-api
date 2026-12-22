"""Transport-independent request handling: (method, path, payload) -> (status, body).

Keeping this pure makes the API logic unit-testable without sockets; the
stdlib HTTP adapter in server.py is a thin shell around it.
"""
from __future__ import annotations

import time

from .model import FEATURE_NAMES, FEATURE_SCHEMA, ChurnModel

MAX_BATCH = 100
MAX_PATH_CHARS = 2048
MAX_REPORTED_INSTANCE_ERRORS = 20


class PredictionService:
    def __init__(self, model: ChurnModel | None = None):
        self.model = model or ChurnModel()
        self.started_at = time.time()
        self.request_count = 0
        self.prediction_count = 0

    def handle(self, method: str, path: str, payload=None) -> tuple[int, dict]:
        self.request_count += 1
        if not isinstance(path, str) or len(path) > MAX_PATH_CHARS:
            return 414, {"error": "path too long"}
        path = path.split("?")[0].rstrip("/") or "/"
        if path == "/health":
            if method != "GET":
                return 405, {"error": "method not allowed", "allowed": ["GET"]}
            return 200, {"status": "ok", "model_version": self.model.version,
                         "uptime_seconds": round(time.time() - self.started_at, 3),
                         "requests_served": self.request_count,
                         "predictions_served": self.prediction_count}
        if path == "/predict":
            if method != "POST":
                return 405, {"error": "method not allowed", "allowed": ["POST"]}
            return self._predict(payload)
        if path == "/schema":
            if method != "GET":
                return 405, {"error": "method not allowed", "allowed": ["GET"]}
            return 200, {"features": {k: {"min": v[0], "max": v[1]}
                                      for k, v in FEATURE_SCHEMA.items()},
                         "example": {name: 1 for name in FEATURE_NAMES}}
        # Fixed message: never echo an attacker-controlled path back.
        return 404, {"error": "unknown path",
                     "available": ["/health", "/predict", "/schema"]}

    def _predict(self, payload) -> tuple[int, dict]:
        if not isinstance(payload, dict):
            return 400, {"error": "request body must be a JSON object"}
        if "instances" in payload:  # batch mode
            instances = payload["instances"]
            if not isinstance(instances, list) or not instances:
                return 400, {"error": "instances must be a non-empty list"}
            if len(instances) > MAX_BATCH:
                return 400, {"error": f"batch too large: {len(instances)} > {MAX_BATCH}"}
            predictions, errors = [], {}
            for i, features in enumerate(instances):
                errs = self.model.validate(features)
                if errs:
                    errors[str(i)] = errs
                else:
                    predictions.append(self.model.predict_one(features))
            if errors:
                reported = dict(list(errors.items())[:MAX_REPORTED_INSTANCE_ERRORS])
                body = {"error": "validation failed for some instances",
                        "instance_errors": reported}
                if len(errors) > len(reported):
                    body["instance_errors_truncated"] = True
                return 400, body
            self.prediction_count += len(predictions)
            return 200, {"predictions": predictions, "count": len(predictions)}
        if "features" in payload:  # single mode
            errors = self.model.validate(payload["features"])
            if errors:
                return 400, {"error": "validation failed", "details": errors}
            self.prediction_count += 1
            return 200, self.model.predict_one(payload["features"])
        return 400, {"error": "body must contain 'features' (single) or "
                              "'instances' (batch)"}
