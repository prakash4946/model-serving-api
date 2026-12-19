"""Run the server: python3 app.py  (PORT env var, default 8000)."""
import os

from src.server import serve

if __name__ == "__main__":
    serve(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
