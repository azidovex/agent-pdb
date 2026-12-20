"""Local-first stdlib HTTP server for the offline agent-pdb Web UI."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import warnings
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from agent_pdb.diff import diff_runs
from agent_pdb.models import RunRecord, RunStatus
from agent_pdb.redactor import Redactor
from agent_pdb.store import RunNotFoundError, TraceStore, TraceStoreError
from agent_pdb.web.template import render_web_ui_html

_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data:; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)

# Strict allowlist for run IDs in URL segments: prevents traversal or control chars.
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_API_RUN_DETAIL_RE = re.compile(r"^/api/runs/([^/]+)$")


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` resolves to a local loopback address."""
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _validate_run_id_segment(raw_segment: str) -> str | None:
    """Validate and decode a run_id URL segment, rejecting path traversal attempts."""
    decoded = unquote(raw_segment)
    if ".." in decoded or "/" in decoded or "\\" in decoded or "\x00" in decoded:
        return None
    if not _SAFE_RUN_ID_RE.match(decoded):
        return None
    return decoded


def _redact_run_for_api(run: RunRecord, redactor: Redactor) -> dict[str, Any]:
    """Re-redact a RunRecord and return a JSON-serializable dictionary."""
    scrubbed = redactor.redact_run(run).model_copy(
        update={
            "name": redactor.redact_text(run.name),
            "tags": [redactor.redact_text(tag) for tag in run.tags],
        }
    )
    data: dict[str, Any] = scrubbed.model_dump(mode="json")
    return data


class TraceWebServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server carrying a :class:`TraceStore` and :class:`Redactor`."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: TraceStore,
        *,
        redactor: Redactor | None = None,
    ) -> None:
        """Initialize the HTTP server bound to ``server_address``."""
        self.store = store
        self.redactor = redactor if redactor is not None else Redactor()
        try:
            if ipaddress.ip_address(server_address[0]).version == 6:
                self.address_family = socket.AF_INET6
        except ValueError:
            pass
        super().__init__(server_address, _TraceRequestHandler)


class _TraceRequestHandler(BaseHTTPRequestHandler):
    """Strict-route HTTP request handler for the offline agent-pdb Web UI."""

    server: TraceWebServer

    def log_message(self, format: str, *args: Any) -> None:
        """Silence default stderr access logs to keep CLI and test output clean."""
        return

    def _send_security_headers(self) -> None:
        """Attach defense-in-depth HTTP security headers to every response."""
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
        self.send_header("Cache-Control", "no-store")

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Serialize ``payload`` as UTF-8 JSON with strict security headers."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_doc: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send an HTML5 response with strict security headers."""
        body = html_doc.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Dispatch GET requests strictly against the allowed API and UI routes."""
        parsed = urlsplit(self.path)
        raw_path = parsed.path

        # Reject any path traversal sequences anywhere in the raw URL path.
        if ".." in raw_path or "%2e" in raw_path.lower() or "\\" in raw_path:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        if raw_path == "/":
            self._send_html(render_web_ui_html())
            return

        if raw_path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if raw_path == "/api/runs":
            self._handle_list_runs(parsed.query)
            return

        if raw_path == "/api/diff":
            self._handle_diff(parsed.query)
            return

        match = _API_RUN_DETAIL_RE.match(raw_path)
        if match is not None:
            run_id = _validate_run_id_segment(match.group(1))
            if run_id is None:
                self._send_json({"error": "Invalid run identifier"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._handle_get_run(run_id)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def _handle_list_runs(self, query_string: str) -> None:
        """Serve ``GET /api/runs`` with optional ``limit`` and ``status`` filters."""
        params = parse_qs(query_string, keep_blank_values=False)
        limit = 50
        if "limit" in params:
            try:
                limit = max(1, min(500, int(params["limit"][0])))
            except ValueError:
                self._send_json({"error": "Invalid limit parameter"}, status=HTTPStatus.BAD_REQUEST)
                return

        status_filter: RunStatus | None = None
        if "status" in params:
            try:
                status_filter = RunStatus(params["status"][0])
            except ValueError:
                self._send_json(
                    {"error": f"Invalid status parameter: {params['status'][0]}"},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

        try:
            runs = self.server.store.list_runs(
                limit=limit,
                status=status_filter,
                include_steps=False,
            )
        except TraceStoreError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        payload = [_redact_run_for_api(r, self.server.redactor) for r in runs]
        self._send_json({"runs": payload})

    def _handle_get_run(self, run_id: str) -> None:
        """Serve ``GET /api/runs/<run_id>`` with full redacted steps."""
        try:
            run = self.server.store.find_run_by_prefix(run_id, include_steps=True)
        except RunNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except TraceStoreError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json(_redact_run_for_api(run, self.server.redactor))

    def _handle_diff(self, query_string: str) -> None:
        """Serve ``GET /api/diff?a=<id>&b=<id>`` with redacted diff output."""
        params = parse_qs(query_string, keep_blank_values=False)
        raw_a = params.get("a", [None])[0]
        raw_b = params.get("b", [None])[0]
        if not raw_a or not raw_b:
            self._send_json(
                {"error": "Query parameters 'a' and 'b' are required."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        id_a = _validate_run_id_segment(raw_a)
        id_b = _validate_run_id_segment(raw_b)
        if id_a is None or id_b is None:
            self._send_json({"error": "Invalid run identifier."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            run_a = self.server.store.find_run_by_prefix(id_a, include_steps=True)
            run_b = self.server.store.find_run_by_prefix(id_b, include_steps=True)
        except RunNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except TraceStoreError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        redacted_a = self.server.redactor.redact_run(run_a)
        redacted_b = self.server.redactor.redact_run(run_b)
        diff = diff_runs(redacted_a, redacted_b)
        self._send_json(diff.model_dump(mode="json"))


def create_server(
    store: TraceStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    redactor: Redactor | None = None,
) -> TraceWebServer:
    """Create a configured :class:`TraceWebServer` bound to ``(host, port)``.

    Emits a :class:`UserWarning` if ``host`` is not a loopback address.

    Args:
        store: Open :class:`TraceStore` backing API queries.
        host: Bind host address (defaults strictly to ``127.0.0.1``).
        port: TCP port to bind (use ``0`` for an ephemeral OS-assigned port).
        redactor: Optional :class:`Redactor` applied before serving API responses.

    Returns:
        Ready-to-serve :class:`TraceWebServer` instance.
    """
    if not is_loopback_host(host):
        warnings.warn(
            f"Binding agent-pdb Web UI to non-loopback host '{host}' exposes local traces "
            "to the network. Use '127.0.0.1' unless you explicitly trust your network.",
            UserWarning,
            stacklevel=2,
        )
    return TraceWebServer((host, port), store, redactor=redactor)


def serve_ui(
    store: TraceStore,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    redactor: Redactor | None = None,
) -> None:
    """Start the offline Web UI server and block until interrupted with Ctrl-C.

    Args:
        store: Open :class:`TraceStore`.
        host: Bind host address (defaults to ``127.0.0.1``).
        port: TCP port to listen on (defaults to ``8765``).
        open_browser: When True, open the UI URL in the default local browser.
        redactor: Optional :class:`Redactor` applied to all API responses.
    """
    server = create_server(store, host=host, port=port, redactor=redactor)
    bound_addr = server.server_address
    raw_host = bound_addr[0]
    bound_host = raw_host.decode("utf-8") if isinstance(raw_host, bytes) else str(raw_host)
    bound_port = int(bound_addr[1])
    display_host = f"[{bound_host}]" if ":" in bound_host else bound_host
    url = f"http://{display_host}:{bound_port}/"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
