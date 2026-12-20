"""HTTP integration and security tests for agent_pdb.web.server."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from agent_pdb.models import RunRecord, RunStatus, StepKind, StepRecord
from agent_pdb.store import TraceStore
from agent_pdb.web import create_server, is_loopback_host


@contextmanager
def _running_server(store: TraceStore) -> Iterator[tuple[str, int]]:
    """Start TraceWebServer on an ephemeral loopback port in a background thread."""
    server = create_server(store, host="127.0.0.1", port=0)
    raw_host, port = server.server_address[:2]
    host = raw_host.decode("utf-8") if isinstance(raw_host, bytes) else str(raw_host)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield host, int(port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _http_get(host: str, port: int, path: str) -> tuple[int, dict[str, str], str]:
    """Perform a raw HTTP GET request without URL normalization (to test traversal)."""
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def test_is_loopback_host_and_non_loopback_warning() -> None:
    """is_loopback_host accepts localhost/127.0.0.1/::1 and rejects 0.0.0.0; non-loopback warns."""
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("example.com") is False

    with TraceStore(":memory:") as store:
        with pytest.warns(UserWarning, match="non-loopback"):
            srv = create_server(store, host="0.0.0.0", port=0)
        srv.server_close()


def test_web_ui_routes_security_headers_xss_cdn_and_redaction(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Verify UI, API routes, security headers, zero CDN/innerHTML, 404 traversal, redaction."""
    secret = "sk-proj-WebApiSecretKey1234567890abcd"

    # Store with redact_secrets=False so we prove the Web API boundary re-redacts!
    with TraceStore(":memory:", redact_secrets=False) as store:
        run_a = make_run(
            run_id="run-web-aaa1",
            name=f"agent-{secret}",
            status=RunStatus.COMPLETED,
            steps=[
                make_step(
                    step_index=1,
                    run_id="run-web-aaa1",
                    kind=StepKind.TOOL,
                    name="fetch",
                    input_data={"api_key": "raw-web-secret"},
                    output_data={"text": f"leaked {secret}"},
                )
            ],
        )
        run_b = make_run(
            run_id="run-web-bbb2",
            name="agent-b",
            status=RunStatus.FAILED,
            steps=[
                make_step(
                    step_index=1,
                    run_id="run-web-bbb2",
                    kind=StepKind.TOOL,
                    name="fetch",
                    input_data={"api_key": "raw-web-secret"},
                    output_data={"text": "different output"},
                )
            ],
        )
        store.create_run(run_a)
        store.create_run(run_b)

        with _running_server(store) as (host, port):
            assert host == "127.0.0.1"

            # 1. Root HTML UI: offline, zero external CDNs, zero innerHTML, strict headers
            status, headers, html_body = _http_get(host, port, "/")
            assert status == 200
            assert headers["content-type"].startswith("text/html")
            assert headers["x-content-type-options"] == "nosniff"
            assert "content-security-policy" in headers
            assert "innerHTML" not in html_body
            assert "http://" not in html_body
            assert "https://" not in html_body

            # 2. Health endpoint
            status, headers, body = _http_get(host, port, "/api/health")
            assert status == 200
            assert headers["content-type"] == "application/json; charset=utf-8"
            assert headers["x-content-type-options"] == "nosniff"
            assert "content-security-policy" in headers
            assert json.loads(body) == {"status": "ok"}

            # 3. List runs (with redaction + filters + bad params)
            status, _, body = _http_get(host, port, "/api/runs?limit=10")
            assert status == 200
            assert secret not in body
            data: dict[str, Any] = json.loads(body)
            assert len(data["runs"]) == 2

            status, _, body = _http_get(host, port, "/api/runs?status=failed")
            assert status == 200
            assert len(json.loads(body)["runs"]) == 1

            assert _http_get(host, port, "/api/runs?limit=notanint")[0] == 400
            assert _http_get(host, port, "/api/runs?status=bogus")[0] == 400

            # 4. Run detail (with prefix match + re-redaction + 404 + bad id)
            status, _, body = _http_get(host, port, "/api/runs/run-web-aaa")
            assert status == 200
            assert secret not in body
            assert "raw-web-secret" not in body
            assert "[REDACTED]" in body
            detail = json.loads(body)
            assert detail["run_id"] == "run-web-aaa1"
            assert len(detail["steps"]) == 1

            assert _http_get(host, port, "/api/runs/nonexistent")[0] == 404
            assert _http_get(host, port, "/api/runs/bad%20id!")[0] == 400

            # 5. Diff endpoint
            status, _, body = _http_get(host, port, "/api/diff?a=run-web-aaa1&b=run-web-bbb2")
            assert status == 200
            assert secret not in body
            diff_data = json.loads(body)
            assert diff_data["identical"] is False
            assert diff_data["first_diverging_step"] == 1

            assert _http_get(host, port, "/api/diff?a=run-web-aaa1")[0] == 400
            assert _http_get(host, port, "/api/diff?a=bad!id&b=run-web-bbb2")[0] == 400
            assert _http_get(host, port, "/api/diff?a=missing&b=run-web-bbb2")[0] == 404

            # 6. Path traversal & unknown routes MUST return 404
            for bad_path in (
                "/../etc/passwd",
                "/%2e%2e/etc/passwd",
                "/api/runs/../../etc/passwd",
                "/unknown/route",
            ):
                st_code, _, _ = _http_get(host, port, bad_path)
                assert st_code == 404, f"Expected 404 for {bad_path}, got {st_code}"


def test_web_regression_ipv6_loopback() -> None:
    """Regression: TraceWebServer supports IPv6 loopback '::1' cleanly."""
    with TraceStore(":memory:") as store:
        try:
            server = create_server(store, host="::1", port=0)
        except OSError:
            pytest.skip("Host environment does not support IPv6 loopback ::1")
        port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("::1", port, timeout=5)
            try:
                conn.request("GET", "/api/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 200
                assert body == {"status": "ok"}
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)
