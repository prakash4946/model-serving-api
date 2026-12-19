# model-serving-api

Prediction service for a churn model using only the Python standard library
(`http.server`) — runnable anywhere with no web framework — with request
validation, batch prediction, a Dockerfile, and a localhost load test
producing real latency/throughput numbers. An optional FastAPI version is
included and clearly labelled.

## Problem

Serving is where models meet reality: malformed requests, batch traffic,
health checks for orchestrators, and latency budgets. This project keeps the
request-handling logic transport-independent so it is unit-testable without
sockets, then wraps it in a thin HTTP adapter.

## Approach

- **Model (synthetic training data, seeded):** NumPy logistic regression over
  5 named features (age, income_k, tenure_months, monthly_spend,
  support_tickets), trained deterministically at startup. In production the
  weights would load from a registry artifact.
- **Service logic** (`src/service.py`): pure `(method, path, payload) ->
  (status, body)` handler.
  - `GET /health` — status, model version, uptime, request/prediction counts
  - `GET /schema` — feature names and accepted ranges
  - `POST /predict` — `{"features": {...}}` single, or
    `{"instances": [...]}` batch (max 100); validation reports every problem
    (missing/unknown/wrong-type/out-of-range, per-instance in batch mode)
    with HTTP 400; 404/405 handled explicitly.
- **Transport** (`src/server.py`): `ThreadingHTTPServer`. Listen backlog is
  raised from the default 5 to 128 — at concurrency 10 the default backlog
  produced ~1s tail latency in the load test (measured, then fixed).
- **Load test** (`src/load_test.py`): urllib, 200 requests at concurrency 10
  against localhost, reporting throughput and p50/p95/p99 latency.
- **Dockerfile:** `python:3.12-slim`, healthcheck against `/health`
  (provided; not built in this environment).
- **Optional FastAPI** (`fastapi_app.py`): same service logic behind FastAPI.
  FastAPI is **not installed here and this file has not been executed**; it
  exits with instructions if imported without the dependency.

## How to run

```bash
pip install -r requirements.txt   # numpy only
python3 demo.py                   # localhost demo + load test -> results.json
python3 app.py                    # serve on :8000 (PORT env var)
python3 -m unittest discover -s tests -v
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"features": {"age": 41, "income_k": 72, "tenure_months": 18, "monthly_spend": 95, "support_tickets": 3}}'
```

## Actual results (from `python3 demo.py`, see `results.json`)

- Train accuracy on synthetic data: **0.8067**
- Example prediction: churn probability **0.6395** (prediction 1); a loyal
  variant (96 months tenure, 0 tickets) scores **0.0403**
- Invalid request correctly returns 400 listing all five problems
- **Load test (200 requests, concurrency 10, localhost, this shared
  machine): 196.5 req/s, 0 errors, latency mean 50.1ms / p50 59.3ms /
  p95 99.1ms / p99 110.8ms.** The handler logic itself is ~0.2ms/call; the
  rest is HTTP/thread overhead and CPU contention on this box, so treat
  these as a floor for the stack, not a production benchmark. Numbers will
  vary per run/machine.

## Limitations

- No auth, rate limiting, TLS, or request logging; `http.server` is not a
  production server (the FastAPI variant + a real ASGI server is the path).
- Model retrains on synthetic data at startup instead of loading a versioned
  artifact; no A/B or shadow deployment support.
- Load test is loopback-only, single-process, single payload shape.
