"""Compatibility entry point serving the built Vue app alongside the backend."""
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from backend.api import app

dist = Path(__file__).with_name("dist")
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
