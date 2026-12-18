"""Render entry point. Serve the same ASGI application without buffering a proxy hop."""
from src.memory import log_memory

log_memory("Render process startup")

from src.api import app

app.state.render = True
