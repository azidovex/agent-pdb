"""Portable, redacted exporters for agent runs and CI check results."""

from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any

from agent_pdb.models import CheckResult, RunRecord, RunStatus, StepKind, StepRecord
from agent_pdb.redactor import Redactor

# XML 1.0 forbids control characters other than HT (0x09), LF (0x0A), and CR (0x0D).
_INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")


def _sanitize_xml_text(text: str) -> str:
    """Strip characters that are illegal in XML 1.0 documents."""
    return _INVALID_XML_CHARS_RE.sub("", text)


def _redact_run_deep(run: RunRecord, redactor: Redactor) -> RunRecord:
    """Return a deeply redacted copy of a RunRecord including name and tags."""
    scrubbed = redactor.redact_run(run)
    return scrubbed.model_copy(
        update={
            "name": redactor.redact_text(scrubbed.name),
            "tags": [redactor.redact_text(tag) for tag in scrubbed.tags],
        }
    )


def _format_json_pretty(value: Any) -> str:
    """Format an already-redacted value as readable indented JSON."""
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _escape(text: str) -> str:
    """HTML-escape text including single and double quotes."""
    return html.escape(text, quote=True)


def export_json(run: RunRecord, redactor: Redactor | None = None) -> str:
    """Export a :class:`RunRecord` as a pretty-printed, redacted JSON string.

    Always re-redacts the run before serializing so secrets cannot leak even if
    the trace was originally recorded with redaction disabled.

    Args:
        run: The :class:`RunRecord` to export.
        redactor: Optional :class:`Redactor` instance. Defaults to a standard
            :class:`Redactor` with all built-in secret patterns.

    Returns:
        Formatted JSON string representing the redacted run.
    """
    active_redactor = redactor if redactor is not None else Redactor()
    safe_run = _redact_run_deep(run, active_redactor)
    return safe_run.model_dump_json(indent=2)


def _render_html_step_block(label: str, payload: Any) -> str:
    """Render an escaped, collapsible JSON payload block for an HTML step."""
    if payload is None:
        return ""
    if isinstance(payload, dict) and not payload:
        return ""
    escaped_label = _escape(label)
    escaped_json = _escape(_format_json_pretty(payload))
    return (
        f'<div class="payload-block">'
        f'<div class="payload-label">{escaped_label}</div>'
        f'<pre class="code-box"><code>{escaped_json}</code></pre>'
        f"</div>"
    )


def _step_badge_class(kind: StepKind) -> str:
    """Map a StepKind to a CSS badge class name."""
    mapping = {
        StepKind.LLM: "badge-llm",
        StepKind.TOOL: "badge-tool",
        StepKind.STATE: "badge-state",
        StepKind.ERROR: "badge-error",
        StepKind.AGENT: "badge-agent",
    }
    return mapping.get(kind, "badge-agent")


def _status_badge_class(status: RunStatus) -> str:
    """Map a RunStatus to a CSS status class name."""
    mapping = {
        RunStatus.COMPLETED: "status-completed",
        RunStatus.FAILED: "status-failed",
        RunStatus.REPLAYED: "status-replayed",
        RunStatus.RUNNING: "status-running",
    }
    return mapping.get(status, "status-running")


def _render_html_step(step: StepRecord, max_duration_ms: float) -> str:
    """Render a single redacted StepRecord as a strictly escaped HTML card."""
    bar_pct = (
        min(100.0, max(2.0, (step.duration_ms / max_duration_ms) * 100.0))
        if max_duration_ms > 0.0 and step.duration_ms > 0.0
        else 2.0
    )
    badge_cls = _step_badge_class(step.kind)
    replayed_pill = '<span class="badge badge-replayed">replayed</span>' if step.replayed else ""
    error_pill = '<span class="badge badge-error">error</span>' if step.error else ""

    token_summary = ""
    if step.tokens is not None:
        token_summary = (
            f'<span class="step-meta-chip">'
            f"{step.tokens.total_tokens} tok"
            f" (${step.tokens.cost_usd:.5f})"
            f"</span>"
        )

    error_block = ""
    if step.error is not None:
        err_title = f"{step.error_type}: " if step.error_type else ""
        error_block = (
            '<div class="error-box">'
            f"<strong>Error:</strong> {_escape(err_title + step.error)}"
            "</div>"
        )

    blocks = "".join(
        [
            error_block,
            _render_html_step_block("Input", step.input_data),
            _render_html_step_block("Output", step.output_data),
            _render_html_step_block("State Snapshot", step.state_snapshot),
            _render_html_step_block("Metadata", step.metadata),
        ]
    )
    if not blocks:
        blocks = '<div class="muted">No payload recorded for this step.</div>'

    return (
        '<details class="step-card">'
        '<summary class="step-summary">'
        f'<span class="step-index">#{step.step_index}</span>'
        f'<span class="badge {badge_cls}">{_escape(step.kind.value)}</span>'
        f"{replayed_pill}{error_pill}"
        f'<span class="step-name">{_escape(step.name)}</span>'
        f"{token_summary}"
        '<span class="latency-wrap">'
        f'<span class="latency-bar" style="width:{bar_pct:.1f}%"></span>'
        f'<span class="latency-text">{step.duration_ms:.1f} ms</span>'
        "</span>"
        "</summary>"
        f'<div class="step-body">{blocks}</div>'
        "</details>"
    )


def export_html(run: RunRecord, redactor: Redactor | None = None) -> str:
    """Export a :class:`RunRecord` as a self-contained, offline, XSS-safe HTML report.

    Zero external CDN dependencies are used. All trace data is re-redacted via
    :class:`Redactor` and strictly HTML-escaped via ``html.escape(..., quote=True)``.

    Args:
        run: The :class:`RunRecord` to export.
        redactor: Optional :class:`Redactor` instance.

    Returns:
        Complete standalone HTML5 document as a string.
    """
    active_redactor = redactor if redactor is not None else Redactor()
    safe_run = _redact_run_deep(run, active_redactor)

    max_step_ms = max((s.duration_ms for s in safe_run.steps), default=0.0)
    steps_html = (
        "\n".join(_render_html_step(step, max_step_ms) for step in safe_run.steps)
        if safe_run.steps
        else '<div class="empty-state">No steps were recorded in this run.</div>'
    )

    lineage_html = ""
    if safe_run.parent_run_id:
        fork_note = (
            f" at step #{safe_run.fork_from_step}" if safe_run.fork_from_step is not None else ""
        )
        lineage_html = (
            '<div class="lineage-banner">'
            f"Forked from parent run <code>{_escape(safe_run.parent_run_id)}</code>"
            f"{_escape(fork_note)}"
            "</div>"
        )

    tags_html = ""
    if safe_run.tags:
        chips = "".join(f'<span class="tag-chip">{_escape(tag)}</span>' for tag in safe_run.tags)
        tags_html = f'<div class="tag-row">{chips}</div>'

    run_error_html = ""
    if safe_run.error:
        run_error_html = (
            '<div class="error-box run-error">'
            f"<strong>Run Error:</strong> {_escape(safe_run.error)}"
            "</div>"
        )

    run_meta_html = ""
    if safe_run.metadata:
        meta_json = _escape(_format_json_pretty(safe_run.metadata))
        run_meta_html = (
            '<details class="meta-card">'
            "<summary>Run Metadata</summary>"
            f'<pre class="code-box"><code>{meta_json}</code></pre>'
            "</details>"
        )

    total_steps = len(safe_run.steps) if safe_run.steps else safe_run.total_steps
    status_cls = _status_badge_class(safe_run.status)
    started_str = safe_run.started_at.isoformat()
    ended_str = safe_run.ended_at.isoformat() if safe_run.ended_at else "running"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>agent-pdb trace: {_escape(safe_run.name)} ({_escape(safe_run.run_id[:12])})</title>
<style>
  :root {{
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --amber: #d29922;
    --purple: #a371f7;
    --cyan: #39c5cf;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #f6f8fa;
      --surface: #ffffff;
      --surface-2: #f0f3f6;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #656d76;
      --accent: #0969da;
      --green: #1a7f37;
      --red: #cf222e;
      --amber: #9a6700;
      --purple: #8250df;
      --cyan: #0e7490;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont,
      "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  header {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  .title-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
  }}
  h1 {{ margin: 0; font-size: 1.4rem; }}
  .run-id {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.85rem;
    color: var(--muted);
    background: var(--surface-2);
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }}
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-top: 14px;
  }}
  .stat-card {{
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
  }}
  .stat-label {{
    font-size: 0.75rem; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
  }}
  .stat-value {{ font-size: 1.1rem; font-weight: 600; margin-top: 2px; }}
  .badge {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .status-completed {{
    background: rgba(63,185,80,0.18); color: var(--green); border: 1px solid var(--green);
  }}
  .status-failed {{
    background: rgba(248,81,73,0.18); color: var(--red); border: 1px solid var(--red);
  }}
  .status-replayed {{
    background: rgba(163,113,247,0.18); color: var(--purple); border: 1px solid var(--purple);
  }}
  .status-running {{
    background: rgba(210,153,34,0.18); color: var(--amber); border: 1px solid var(--amber);
  }}
  .badge-llm {{ background: rgba(88,166,255,0.18); color: var(--accent); }}
  .badge-tool {{ background: rgba(63,185,80,0.18); color: var(--green); }}
  .badge-state {{ background: rgba(57,197,207,0.18); color: var(--cyan); }}
  .badge-error {{ background: rgba(248,81,73,0.18); color: var(--red); }}
  .badge-agent {{ background: rgba(210,153,34,0.18); color: var(--amber); }}
  .badge-replayed {{ background: rgba(163,113,247,0.18); color: var(--purple); }}
  .lineage-banner {{
    margin-top: 12px;
    padding: 8px 12px;
    border-radius: 6px;
    background: rgba(163,113,247,0.12);
    border: 1px solid var(--purple);
    font-size: 0.88rem;
  }}
  .tag-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .tag-chip {{
    font-size: 0.78rem;
    padding: 2px 8px;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }}
  .step-card, .meta-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 10px;
    overflow: hidden;
  }}
  .step-summary {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    cursor: pointer;
    list-style: none;
    flex-wrap: wrap;
  }}
  .step-summary::-webkit-details-marker {{ display: none; }}
  .step-index {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 700;
    color: var(--muted);
    min-width: 34px;
  }}
  .step-name {{ font-weight: 600; flex: 1 1 200px; }}
  .step-meta-chip {{ font-size: 0.8rem; color: var(--muted); }}
  .latency-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-width: 150px;
    justify-content: flex-end;
  }}
  .latency-bar {{
    height: 6px;
    border-radius: 3px;
    background: var(--accent);
    display: inline-block;
    max-width: 80px;
  }}
  .latency-text {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.8rem;
    color: var(--muted);
    min-width: 68px;
    text-align: right;
  }}
  .step-body {{
    border-top: 1px solid var(--border);
    padding: 14px 16px;
    background: var(--surface-2);
  }}
  .payload-block {{ margin-bottom: 12px; }}
  .payload-block:last-child {{ margin-bottom: 0; }}
  .payload-label {{
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 4px;
  }}
  .code-box {{
    margin: 0;
    padding: 10px 12px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow-x: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.84rem;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .error-box {{
    background: rgba(248,81,73,0.12);
    border: 1px solid var(--red);
    color: var(--red);
    padding: 10px 12px;
    border-radius: 6px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .run-error {{ margin-top: 12px; margin-bottom: 0; }}
  .meta-card > summary {{ padding: 10px 16px; cursor: pointer; font-weight: 600; }}
  .meta-card > pre {{ margin: 0 16px 16px 16px; }}
  .muted {{ color: var(--muted); font-size: 0.88rem; }}
  .empty-state {{
    text-align: center;
    padding: 36px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  footer {{
    margin-top: 24px;
    text-align: center;
    font-size: 0.8rem;
    color: var(--muted);
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="title-row">
      <h1>{_escape(safe_run.name)}</h1>
      <span class="badge {status_cls}">{_escape(safe_run.status.value)}</span>
      <span class="run-id">{_escape(safe_run.run_id)}</span>
    </div>
    <div class="muted">Started: {_escape(started_str)} &bull; Ended: {_escape(ended_str)}</div>
    {lineage_html}
    {tags_html}
    {run_error_html}
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-label">Steps</div>
        <div class="stat-value">{total_steps}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Duration</div>
        <div class="stat-value">{safe_run.duration_ms:.1f} ms</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tokens</div>
        <div class="stat-value">{safe_run.total_tokens:,}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Cost (USD)</div>
        <div class="stat-value">${safe_run.total_cost_usd:.5f}</div>
      </div>
    </div>
  </header>
  {run_meta_html}
  <main>
    <h2>Execution Timeline ({total_steps} steps)</h2>
    {steps_html}
  </main>
  <footer>
    Generated offline by <strong>agent-pdb</strong> &bull; Secrets redacted before export
  </footer>
</div>
</body>
</html>
"""


def export_junit(
    runs_or_results: RunRecord | CheckResult | Sequence[RunRecord | CheckResult],
    redactor: Redactor | None = None,
) -> str:
    """Export one or more :class:`RunRecord` or :class:`CheckResult` objects as JUnit XML.

    All content is re-redacted via :class:`Redactor` and properly XML-escaped.

    Args:
        runs_or_results: A single :class:`RunRecord`, a single :class:`CheckResult`,
            or a sequence containing any combination of them.
        redactor: Optional :class:`Redactor` instance.

    Returns:
        Valid UTF-8 JUnit XML document string.
    """
    active_redactor = redactor if redactor is not None else Redactor()

    items: list[RunRecord | CheckResult]
    if isinstance(runs_or_results, (RunRecord, CheckResult)):
        items = [runs_or_results]
    else:
        items = list(runs_or_results)

    testsuites = ET.Element("testsuites")
    testsuite = ET.SubElement(testsuites, "testsuite", name="agent-pdb")

    total_tests = 0
    total_failures = 0
    total_time_s = 0.0

    for item in items:
        total_tests += 1
        if isinstance(item, RunRecord):
            safe_run = _redact_run_deep(item, active_redactor)
            duration_s = max(0.0, safe_run.duration_ms / 1000.0)
            total_time_s += duration_s
            testcase = ET.SubElement(
                testsuite,
                "testcase",
                classname=_sanitize_xml_text(f"agent_pdb.run.{safe_run.run_id}"),
                name=_sanitize_xml_text(safe_run.name),
                time=f"{duration_s:.6f}",
            )
            if safe_run.status == RunStatus.FAILED or safe_run.error is not None:
                total_failures += 1
                msg = safe_run.error or f"Run ended with status '{safe_run.status.value}'."
                failure = ET.SubElement(
                    testcase,
                    "failure",
                    type="RunFailed",
                    message=_sanitize_xml_text(msg),
                )
                step_errors = [
                    f"Step #{s.step_index} ({s.kind.value}:{s.name}): {s.error}"
                    for s in safe_run.steps
                    if s.error
                ]
                body_lines = [msg, *step_errors]
                failure.text = _sanitize_xml_text("\n".join(body_lines))
        else:
            run_id_safe = _sanitize_xml_text(active_redactor.redact_text(item.run_id))
            testcase = ET.SubElement(
                testsuite,
                "testcase",
                classname="agent_pdb.check",
                name=f"check:{run_id_safe}",
                time="0.000000",
            )
            if not item.passed:
                total_failures += 1
                violation_lines = [
                    active_redactor.redact_text(
                        f"[{v.rule}] {v.message} (expected={v.expected!r}, actual={v.actual!r})"
                    )
                    for v in item.violations
                ]
                summary_msg = (
                    violation_lines[0]
                    if violation_lines
                    else f"Contract check failed for run '{run_id_safe}'."
                )
                failure = ET.SubElement(
                    testcase,
                    "failure",
                    type="ContractViolation",
                    message=_sanitize_xml_text(summary_msg),
                )
                failure.text = _sanitize_xml_text("\n".join(violation_lines))

    testsuite.set("tests", str(total_tests))
    testsuite.set("failures", str(total_failures))
    testsuite.set("errors", "0")
    testsuite.set("skipped", "0")
    testsuite.set("time", f"{total_time_s:.6f}")

    testsuites.set("tests", str(total_tests))
    testsuites.set("failures", str(total_failures))
    testsuites.set("errors", "0")
    testsuites.set("time", f"{total_time_s:.6f}")

    ET.indent(testsuites, space="  ")
    xml_body = ET.tostring(testsuites, encoding="unicode", xml_declaration=False)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def format_markdown_summary(
    results: Sequence[CheckResult],
    *,
    runs_by_id: Mapping[str, RunRecord] | None = None,
    redactor: Redactor | None = None,
) -> str:
    """Format contract check results as a GitHub-flavored Markdown summary table.

    Suitable for writing to ``$GITHUB_STEP_SUMMARY`` or posting as a PR comment.

    Args:
        results: Sequence of :class:`CheckResult` evaluations.
        runs_by_id: Optional mapping of ``run_id -> RunRecord`` for extra metrics.
        redactor: Optional :class:`Redactor` to scrub violation messages.

    Returns:
        Markdown string containing an overall summary and per-run table.
    """
    active_redactor = redactor if redactor is not None else Redactor()
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    header_badge = "PASS" if failed_count == 0 else "FAIL"

    lines: list[str] = [
        f"## agent-pdb Trace Check Summary ({header_badge})",
        "",
        f"- **Checked runs:** {len(results)}",
        f"- **Passed:** {passed_count}",
        f"- **Failed:** {failed_count}",
        "",
        "| Run ID | Name | Status | Steps | Duration (ms) | Tokens | Cost (USD) | Result |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    def _md_cell(text: str) -> str:
        return active_redactor.redact_text(text).replace("|", "\\|").replace("\n", " ")

    for res in results:
        run = runs_by_id.get(res.run_id) if runs_by_id is not None else None
        short_id = _md_cell(res.run_id[:12])
        name = _md_cell(run.name) if run is not None else "-"
        status = run.status.value if run is not None else "-"
        steps = str(len(run.steps) if run.steps else run.total_steps) if run is not None else "-"
        duration = f"{run.duration_ms:.1f}" if run is not None else "-"
        tokens = f"{run.total_tokens:,}" if run is not None else "-"
        cost = f"${run.total_cost_usd:.5f}" if run is not None else "-"
        verdict = "PASS" if res.passed else f"FAIL ({len(res.violations)} violation(s))"
        lines.append(
            f"| `{short_id}` | {name} | {status} | {steps} | {duration} | "
            f"{tokens} | {cost} | {verdict} |"
        )

    failed_results = [r for r in results if not r.passed]
    if failed_results:
        lines.extend(["", "### Contract Violations", ""])
        for res in failed_results:
            lines.append(f"- **`{_md_cell(res.run_id[:12])}`**:")
            for violation in res.violations:
                msg = _md_cell(violation.message)
                lines.append(f"  - `{_md_cell(violation.rule)}`: {msg}")

    lines.append("")
    return "\n".join(lines)
