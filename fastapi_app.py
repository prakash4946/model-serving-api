"""OPTIONAL FastAPI version -- not used by demo/tests, not in requirements.

FastAPI is not installed in the build environment, so this file is provided
as the production-shaped alternative and has NOT been executed here. It
reuses the exact same PredictionService logic; only the transport changes.

Run (after `pip install fastapi uvicorn`):
    uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
"""
try:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
except ImportError as exc:  # fail loudly rather than pretending it runs
    raise SystemExit(
        "fastapi_app.py requires fastapi+uvicorn (pip install fastapi uvicorn). "
        "Use app.py for the stdlib server that runs with no extra deps."
    ) from exc

from src.service import PredictionService

service = PredictionService()
app = FastAPI(title="churn prediction service")


@app.get("/health")
def health():
    status, body = service.handle("GET", "/health")
    return JSONResponse(body, status_code=status)


@app.post("/predict")
async def predict(request: Request):
    payload = await request.json()
    status, body = service.handle("POST", "/predict", payload)
    return JSONResponse(body, status_code=status)
