"""OPTIONAL FastAPI version -- not used by demo/tests, not in requirements.

FastAPI is not installed in the build environment, so this file is provided
as the production-shaped alternative and has NOT been executed here. It
reuses the exact same PredictionService logic; only the transport changes.

Run (after `pip install fastapi uvicorn`), loopback by default:
    uvicorn fastapi_app:app --host 127.0.0.1 --port 8000
Only pass a non-loopback --host when you deliberately want to expose it.

Request bodies are capped at the same 64 KiB as the stdlib server:
a middleware rejects oversized/invalid Content-Length up front, and the
endpoint streams the body with a hard cap (covers chunked bodies too).
"""
import json

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
except ImportError as exc:  # fail loudly rather than pretending it runs
    raise SystemExit(
        "fastapi_app.py requires fastapi+uvicorn (pip install fastapi uvicorn). "
        "Use app.py for the stdlib server that runs with no extra deps."
    ) from exc

from src.server import MAX_BODY_BYTES
from src.service import PredictionService

service = PredictionService()
app = FastAPI(title="churn prediction service")


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        if not raw_length.strip().isdigit():
            return JSONResponse({"error": "invalid Content-Length"},
                                status_code=400)
        if int(raw_length) > MAX_BODY_BYTES:
            return JSONResponse({"error": "request body too large"},
                                status_code=413)
    return await call_next(request)


@app.get("/health")
def health():
    status, body = service.handle("GET", "/health")
    return JSONResponse(body, status_code=status)


@app.post("/predict")
async def predict(request: Request):
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            return JSONResponse({"error": "request body too large"},
                                status_code=413)
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        payload = json.loads(raw) if raw else None
    except (json.JSONDecodeError, RecursionError, ValueError,
            UnicodeDecodeError):
        return JSONResponse({"error": "request body is not valid JSON"},
                            status_code=400)
    status, body = service.handle("POST", "/predict", payload)
    return JSONResponse(body, status_code=status)
