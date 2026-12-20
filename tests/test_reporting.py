"""Unit and security tests for agent_pdb.reporting.exporters."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Callable

from agent_pdb.models import (
    CheckResult,
    CheckViolation,
    RunRecord,
    RunStatus,
    StepKind,
    StepRecord,
    TokenUsage,
)
from agent_pdb.reporting import (
    export_html,
    export_json,
    export_junit,
    format_markdown_summary,
)


def test_export_json_redacts_secrets_and_is_valid_json(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """export_json produces valid JSON and re-redacts secrets in run name, tags, and steps."""
    secret = "sk-proj-ExportSecretKey1234567890abcdef"
    step = make_step(
        step_index=1,
        input_data={"api_key": "raw-api-key", "prompt": f"use {secret}"},
        output_data={"text": f"echo {secret}"},
        state_snapshot={"password": "db-password-123"},
        error=f"failed with {secret}",
    )
    run = make_run(
        run_id="run-export-1",
        name=f"agent-{secret}",
        tags=[f"tag:{secret}", "ci"],
        metadata={"client_secret": "meta-secret"},
        steps=[step],
    )

    out = export_json(run)
    assert secret not in out
    assert "raw-api-key" not in out
    assert "db-password-123" not in out
    assert "meta-secret" not in out
    assert "[REDACTED]" in out

    parsed = json.loads(out)
    assert parsed["run_id"] == "run-export-1"
    assert len(parsed["steps"]) == 1


def test_export_html_offline_xss_safe_and_redacted(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """export_html has zero external CDNs, escapes XSS payloads, and redacts secrets."""
    xss = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    secret = "ghp_1234567890abcdefghijklmnopQRSTUV"
    steps = [
        make_step(
            step_index=1,
            kind=StepKind.LLM,
            name=f"model {xss}",
            duration_ms=45.0,
            input_data={"prompt": xss, "token": "secret-tok"},
            output_data={"text": f"key={secret}"},
            state_snapshot={"note": xss},
            tokens=TokenUsage(prompt_tokens=20, completion_tokens=10, cost_usd=0.001),
            metadata={"extra": xss},
            replayed=True,
        ),
        make_step(
            step_index=2,
            kind=StepKind.ERROR,
            name="boom",
            duration_ms=5.0,
            input_data=None,
            output_data=None,
            error=f"Crash: {xss} {secret}",
            error_type="RuntimeError",
        ),
    ]
    run = make_run(
        run_id="run-html-1",
        name=f"XSS Run {xss}",
        status=RunStatus.FAILED,
        parent_run_id="parent-123",
        fork_from_step=2,
        tags=[xss, "offline"],
        metadata={"owner": xss},
        error=f"Top error {xss}",
        steps=steps,
    )

    html_doc = export_html(run)
    assert html_doc.startswith("<!DOCTYPE html>")
    # Zero external CDN links
    assert "http://" not in html_doc
    assert "https://" not in html_doc
    assert "cdn." not in html_doc.lower()
    # XSS must be strictly escaped, never raw
    assert "<script>alert" not in html_doc
    assert "&lt;script&gt;alert" in html_doc
    assert "<img src=x" not in html_doc
    # Secrets redacted
    assert secret not in html_doc
    assert "secret-tok" not in html_doc
    assert "Forked from parent run" in html_doc

    # Empty run HTML also renders cleanly
    empty_html = export_html(make_run(run_id="empty", steps=[]))
    assert "No steps were recorded in this run." in empty_html


def test_export_junit_runs_check_results_control_chars_and_redaction(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """export_junit emits valid XML for RunRecord & CheckResult, strips control chars, redacts."""
    secret = "AKIAIOSFODNN7EXAMPLE"
    ok_run = make_run(run_id="run-ok", name="ok-agent", status=RunStatus.COMPLETED)
    failed_run = make_run(
        run_id="run-fail",
        name="bad\x00agent\x07",
        status=RunStatus.FAILED,
        error=f"Boom \x0b with {secret}",
        steps=[make_step(step_index=1, error=f"step err {secret}")],
    )
    check_pass = CheckResult(run_id="run-ok", passed=True, violations=[])
    check_fail = CheckResult(
        run_id="run-fail",
        passed=False,
        violations=[
            CheckViolation(
                rule="max_steps",
                expected=2,
                actual=5,
                message=f"Exceeded steps with {secret} & <tag>\x00",
            )
        ],
    )

    # Single item + sequence
    single_xml = export_junit(ok_run)
    root_single = ET.fromstring(single_xml)
    assert root_single.attrib["tests"] == "1"
    assert root_single.attrib["failures"] == "0"

    mixed_xml = export_junit([ok_run, failed_run, check_pass, check_fail])
    assert secret not in mixed_xml
    assert "\x00" not in mixed_xml
    assert "\x07" not in mixed_xml
    assert "\x0b" not in mixed_xml

    root = ET.fromstring(mixed_xml)
    assert root.attrib["tests"] == "4"
    assert root.attrib["failures"] == "2"
    suite = root.find("testsuite")
    assert suite is not None
    failures = suite.findall(".//failure")
    assert len(failures) == 2


def test_format_markdown_summary_pass_and_fail(make_run: Callable[..., RunRecord]) -> None:
    """format_markdown_summary formats Markdown table, escapes pipes, and redacts secrets."""
    secret = "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    r1 = make_run(run_id="r-pass-111111", name="good|agent")
    r2 = make_run(run_id="r-fail-222222", name="bad-agent", status=RunStatus.FAILED)

    res_pass = CheckResult(run_id=r1.run_id, passed=True)
    res_fail = CheckResult(
        run_id=r2.run_id,
        passed=False,
        violations=[
            CheckViolation(
                rule="max_cost_usd",
                expected=0.01,
                actual=0.5,
                message=f"Cost too high for {secret}",
            )
        ],
    )

    md_pass = format_markdown_summary([res_pass], runs_by_id={r1.run_id: r1})
    assert "(PASS)" in md_pass
    assert "good\\|agent" in md_pass
    assert "### Contract Violations" not in md_pass

    md_fail = format_markdown_summary(
        [res_pass, res_fail], runs_by_id={r1.run_id: r1, r2.run_id: r2}
    )
    assert "(FAIL)" in md_fail
    assert "### Contract Violations" in md_fail
    assert secret not in md_fail
    assert "[REDACTED]" in md_fail
