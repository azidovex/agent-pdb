"""Local-first, offline Web UI for inspecting and diffing agent-pdb traces."""

from agent_pdb.web.server import (
    TraceWebServer,
    create_server,
    is_loopback_host,
    serve_ui,
)
from agent_pdb.web.template import render_web_ui_html

__all__ = [
    "TraceWebServer",
    "create_server",
    "is_loopback_host",
    "render_web_ui_html",
    "serve_ui",
]
