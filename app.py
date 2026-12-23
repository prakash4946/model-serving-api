"""Run the server: python3 app.py

Binds to 127.0.0.1 by default. Set HOST explicitly (e.g. HOST=0.0.0.0
inside a container, as the Dockerfile does) to expose it, and PORT to
change the port (default 8000).
"""
import os

from src.server import serve

if __name__ == "__main__":
    serve(host=os.environ.get("HOST", "127.0.0.1"),
          port=int(os.environ.get("PORT", "8000")))
