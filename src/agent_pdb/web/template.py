"""Self-contained, offline, XSS-safe HTML/CSS/JS template for the agent-pdb Web UI."""

from __future__ import annotations

_WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>agent-pdb — Offline Trace Debugger</title>
<style>
  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --surface-2: #1f2630;
    --surface-hover: #262e3a;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --red: #f85149;
    --amber: #d29922;
    --purple: #a371f7;
    --cyan: #39c5cf;
  }
  :root[data-theme="light"] {
    --bg: #f6f8fa;
    --surface: #ffffff;
    --surface-2: #f0f3f6;
    --surface-hover: #eaeef2;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #656d76;
    --accent: #0969da;
    --green: #1a7f37;
    --red: #cf222e;
    --amber: #9a6700;
    --purple: #8250df;
    --cyan: #0e7490;
  }
  @media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) {
      --bg: #f6f8fa;
      --surface: #ffffff;
      --surface-2: #f0f3f6;
      --surface-hover: #eaeef2;
      --border: #d0d7de;
      --text: #1f2328;
      --muted: #656d76;
      --accent: #0969da;
      --green: #1a7f37;
      --red: #cf222e;
      --amber: #9a6700;
      --purple: #8250df;
      --cyan: #0e7490;
    }
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont,
      "Segoe UI", Helvetica, Arial, sans-serif;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 1.05rem;
  }
  .brand-pill {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(88, 166, 255, 0.16);
    color: var(--accent);
    border: 1px solid var(--accent);
  }
  .nav-tabs { display: flex; gap: 6px; }
  .btn {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.85rem;
    cursor: pointer;
    font-weight: 500;
  }
  .btn:hover { background: var(--surface-hover); }
  .btn.active {
    background: rgba(88, 166, 255, 0.18);
    border-color: var(--accent);
    color: var(--accent);
  }
  .layout {
    display: grid;
    grid-template-columns: 300px 1fr;
    flex: 1;
    min-height: 0;
  }
  .sidebar {
    background: var(--surface);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .sidebar-head {
    padding: 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    gap: 8px;
  }
  .input {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.85rem;
  }
  .run-list {
    overflow-y: auto;
    flex: 1;
    padding: 8px;
  }
  .run-item {
    padding: 10px 12px;
    border: 1px solid transparent;
    border-radius: 8px;
    cursor: pointer;
    margin-bottom: 6px;
    background: var(--surface-2);
  }
  .run-item:hover { background: var(--surface-hover); }
  .run-item.selected {
    border-color: var(--accent);
    background: rgba(88, 166, 255, 0.12);
  }
  .run-item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
  }
  .run-name {
    font-weight: 600;
    font-size: 0.9rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .run-meta {
    font-size: 0.76rem;
    color: var(--muted);
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  .badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    flex-shrink: 0;
  }
  .status-completed { background: rgba(63,185,80,0.18); color: var(--green); }
  .status-failed { background: rgba(248,81,73,0.18); color: var(--red); }
  .status-replayed { background: rgba(163,113,247,0.18); color: var(--purple); }
  .status-running { background: rgba(210,153,34,0.18); color: var(--amber); }
  .badge-llm { background: rgba(88,166,255,0.18); color: var(--accent); }
  .badge-tool { background: rgba(63,185,80,0.18); color: var(--green); }
  .badge-state { background: rgba(57,197,207,0.18); color: var(--cyan); }
  .badge-error { background: rgba(248,81,73,0.18); color: var(--red); }
  .badge-agent { background: rgba(210,153,34,0.18); color: var(--amber); }
  .badge-replayed { background: rgba(163,113,247,0.18); color: var(--purple); }
  .badge-unchanged { background: rgba(139,148,158,0.18); color: var(--muted); }
  .badge-modified { background: rgba(210,153,34,0.18); color: var(--amber); }
  .badge-added { background: rgba(63,185,80,0.18); color: var(--green); }
  .badge-removed { background: rgba(248,81,73,0.18); color: var(--red); }
  .main {
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .view-pane {
    display: none;
    flex-direction: column;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }
  .view-pane.active { display: flex; }
  .run-header {
    padding: 14px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    flex-shrink: 0;
  }
  .stats-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 10px;
  }
  .stat-pill {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.8rem;
  }
  .filter-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 10px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-2);
    flex-shrink: 0;
  }
  .filter-bar .input { max-width: 280px; }
  .split-body {
    display: grid;
    grid-template-columns: 1fr 1fr;
    flex: 1;
    min-height: 0;
  }
  .timeline-pane, .inspector-pane {
    overflow-y: auto;
    padding: 14px 18px;
    min-height: 0;
  }
  .timeline-pane { border-right: 1px solid var(--border); }
  .step-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 8px;
    background: var(--surface);
    cursor: pointer;
  }
  .step-row:hover { background: var(--surface-hover); }
  .step-row.selected {
    border-color: var(--accent);
    background: rgba(88, 166, 255, 0.12);
  }
  .step-num { width: 32px; color: var(--muted); font-weight: 700; font-size: 0.82rem; }
  .step-title {
    flex: 1; font-weight: 600; font-size: 0.88rem;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .latency-cell {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 120px;
    justify-content: flex-end;
  }
  .latency-bar {
    height: 6px;
    border-radius: 3px;
    background: var(--accent);
    max-width: 60px;
  }
  .latency-val { font-size: 0.76rem; color: var(--muted); min-width: 56px; text-align: right; }
  .section-title {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin: 14px 0 6px 0;
    font-weight: 700;
  }
  .json-pre {
    margin: 0;
    padding: 10px 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 0.82rem;
    white-space: pre-wrap;
    word-break: break-word;
    overflow-x: auto;
  }
  .error-banner {
    margin-top: 8px;
    padding: 8px 12px;
    border-radius: 6px;
    background: rgba(248,81,73,0.14);
    border: 1px solid var(--red);
    color: var(--red);
    font-size: 0.85rem;
    white-space: pre-wrap;
  }
  .diff-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    flex-shrink: 0;
  }
  .select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.85rem;
    min-width: 220px;
  }
  .diff-body { overflow-y: auto; padding: 16px 18px; flex: 1; }
  .diff-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 10px;
  }
  .diff-card.first-div { border-color: var(--red); }
  .diff-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 8px;
  }
  .empty { color: var(--muted); padding: 24px; text-align: center; font-size: 0.9rem; }
  @media (max-width: 920px) {
    .layout { grid-template-columns: 1fr; }
    .split-body { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span>agent-pdb</span>
      <span class="brand-pill">offline local debugger</span>
    </div>
    <div class="nav-tabs">
      <button id="tab-timeline" class="btn active" type="button">Timeline</button>
      <button id="tab-diff" class="btn" type="button">Diff Runs</button>
      <button id="btn-theme" class="btn" type="button">Theme</button>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar">
      <div class="sidebar-head">
        <input id="run-search" class="input" type="search" placeholder="Filter runs..." />
        <button id="btn-refresh" class="btn" type="button">Refresh</button>
      </div>
      <div id="run-list" class="run-list"></div>
    </aside>

    <main class="main">
      <section id="view-timeline" class="view-pane active">
        <div id="run-header" class="run-header">
          <div class="empty">Select a run from the sidebar to inspect its timeline.</div>
        </div>
        <div class="filter-bar">
          <input
            id="step-search" class="input" type="search"
            placeholder="Search steps (name, input, output, error)..."
          />
          <button class="btn active" data-kind="all" type="button">All</button>
          <button class="btn" data-kind="llm" type="button">LLM</button>
          <button class="btn" data-kind="tool" type="button">Tool</button>
          <button class="btn" data-kind="state" type="button">State</button>
          <button class="btn" data-kind="error" type="button">Error</button>
          <button class="btn" data-kind="replayed" type="button">Replayed</button>
        </div>
        <div class="split-body">
          <div id="timeline-pane" class="timeline-pane">
            <div class="empty">No steps selected.</div>
          </div>
          <div id="inspector-pane" class="inspector-pane">
            <div class="empty">Click a step to inspect input, output, state, and metadata.</div>
          </div>
        </div>
      </section>

      <section id="view-diff" class="view-pane">
        <div class="diff-controls">
          <label>Run A: <select id="diff-a" class="select"></select></label>
          <label>Run B: <select id="diff-b" class="select"></select></label>
          <button id="btn-compare" class="btn active" type="button">Compare</button>
        </div>
        <div id="diff-body" class="diff-body">
          <div class="empty">Select two runs above and click Compare.</div>
        </div>
      </section>
    </main>
  </div>

<script>
(function() {
  "use strict";

  const state = {
    runs: [],
    selectedRunId: null,
    activeRun: null,
    selectedStepIndex: null,
    kindFilter: "all",
    stepQuery: "",
    runQuery: "",
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function statusClass(status) {
    return "badge status-" + String(status || "running");
  }

  function kindClass(kind) {
    return "badge badge-" + String(kind || "agent");
  }

  function formatJson(value) {
    try {
      return JSON.stringify(value, null, 2);
    } catch (_) {
      return String(value);
    }
  }

  async function fetchJson(url) {
    const resp = await fetch(url, { headers: { "Accept": "application/json" } });
    if (!resp.ok) {
      let msg = "HTTP " + resp.status;
      try {
        const err = await resp.json();
        if (err && err.error) msg = err.error;
      } catch (_) {}
      throw new Error(msg);
    }
    return resp.json();
  }

  function renderRunList() {
    const container = document.getElementById("run-list");
    clear(container);
    const q = state.runQuery.trim().toLowerCase();
    const filtered = state.runs.filter((r) => {
      if (!q) return true;
      return (
        String(r.name || "").toLowerCase().includes(q) ||
        String(r.run_id || "").toLowerCase().includes(q) ||
        String(r.status || "").toLowerCase().includes(q)
      );
    });

    if (filtered.length === 0) {
      container.appendChild(el("div", "empty", "No matching runs found."));
      return;
    }

    for (const run of filtered) {
      const card = el("div", "run-item" + (run.run_id === state.selectedRunId ? " selected" : ""));
      const top = el("div", "run-item-top");
      top.appendChild(el("span", "run-name", run.name));
      top.appendChild(el("span", statusClass(run.status), run.status));
      card.appendChild(top);

      const meta = el("div", "run-meta");
      meta.appendChild(el("span", "mono", String(run.run_id).slice(0, 10)));
      meta.appendChild(el("span", null, (run.total_steps || 0) + " steps"));
      meta.appendChild(el("span", null, Number(run.duration_ms || 0).toFixed(1) + " ms"));
      if (run.parent_run_id) {
        meta.appendChild(
          el("span", "badge badge-replayed", "fork #" + (run.fork_from_step || "?"))
        );
      }
      card.appendChild(meta);

      card.addEventListener("click", () => selectRun(run.run_id));
      container.appendChild(card);
    }
  }

  function populateDiffSelectors() {
    const selA = document.getElementById("diff-a");
    const selB = document.getElementById("diff-b");
    const prevA = selA.value;
    const prevB = selB.value;
    clear(selA);
    clear(selB);

    for (const run of state.runs) {
      const label = String(run.run_id).slice(0, 10) + " — " + run.name + " (" + run.status + ")";
      const optA = el("option", null, label);
      optA.value = run.run_id;
      const optB = el("option", null, label);
      optB.value = run.run_id;
      selA.appendChild(optA);
      selB.appendChild(optB);
    }
    if (prevA) selA.value = prevA;
    if (prevB) selB.value = prevB;
    else if (state.runs.length >= 2) {
      selA.value = state.runs[1].run_id;
      selB.value = state.runs[0].run_id;
    }
  }

  function renderRunHeader(run) {
    const header = document.getElementById("run-header");
    clear(header);
    if (!run) {
      header.appendChild(el("div", "empty", "Select a run from the sidebar."));
      return;
    }

    const titleRow = el("div", "run-item-top");
    const left = el("div");
    left.appendChild(el("strong", null, run.name + " "));
    left.appendChild(el("span", "mono", run.run_id));
    titleRow.appendChild(left);
    titleRow.appendChild(el("span", statusClass(run.status), run.status));
    header.appendChild(titleRow);

    const stats = el("div", "stats-row");
    const stepCount = Array.isArray(run.steps) ? run.steps.length : (run.total_steps || 0);
    stats.appendChild(el("div", "stat-pill", "Steps: " + stepCount));
    const durText = "Duration: " + Number(run.duration_ms || 0).toFixed(1) + " ms";
    const tokText = "Tokens: " + Number(run.total_tokens || 0).toLocaleString();
    const costText = "Cost: $" + Number(run.total_cost_usd || 0).toFixed(5);
    stats.appendChild(el("div", "stat-pill", durText));
    stats.appendChild(el("div", "stat-pill", tokText));
    stats.appendChild(el("div", "stat-pill", costText));
    if (run.parent_run_id) {
      const forkText =
        "Forked from " + String(run.parent_run_id).slice(0, 10) +
        " @ step #" + (run.fork_from_step || "?");
      stats.appendChild(el("div", "stat-pill", forkText));
    }
    header.appendChild(stats);

    if (run.error) {
      header.appendChild(el("div", "error-banner", "Run Error: " + run.error));
    }
  }

  function stepMatchesFilter(step) {
    if (state.kindFilter === "replayed" && !step.replayed) return false;
    if (state.kindFilter === "error" && step.kind !== "error" && !step.error) return false;
    if (
      state.kindFilter !== "all" &&
      state.kindFilter !== "replayed" &&
      state.kindFilter !== "error" &&
      step.kind !== state.kindFilter
    ) {
      return false;
    }
    const q = state.stepQuery.trim().toLowerCase();
    if (!q) return true;
    const hay = [
      step.name,
      step.kind,
      step.error || "",
      formatJson(step.input_data),
      formatJson(step.output_data),
      formatJson(step.state_snapshot),
    ].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function renderTimeline() {
    const pane = document.getElementById("timeline-pane");
    clear(pane);
    const run = state.activeRun;
    if (!run || !Array.isArray(run.steps) || run.steps.length === 0) {
      pane.appendChild(el("div", "empty", "No steps recorded in this run."));
      return;
    }

    const filtered = run.steps.filter(stepMatchesFilter);
    if (filtered.length === 0) {
      pane.appendChild(el("div", "empty", "No steps match the current filter."));
      return;
    }

    const maxMs = Math.max(...run.steps.map((s) => Number(s.duration_ms || 0)), 1);

    for (const step of filtered) {
      const row = el(
        "div",
        "step-row" + (step.step_index === state.selectedStepIndex ? " selected" : "")
      );
      row.appendChild(el("span", "step-num mono", "#" + step.step_index));
      row.appendChild(el("span", kindClass(step.kind), step.kind));
      if (step.replayed) row.appendChild(el("span", "badge badge-replayed", "replayed"));
      if (step.error) row.appendChild(el("span", "badge badge-error", "err"));
      row.appendChild(el("span", "step-title", step.name));

      const lat = el("div", "latency-cell");
      const bar = el("span", "latency-bar");
      const pct = Math.max(4, Math.min(100, (Number(step.duration_ms || 0) / maxMs) * 100));
      bar.style.width = pct.toFixed(1) + "px";
      lat.appendChild(bar);
      const latVal = Number(step.duration_ms || 0).toFixed(1) + " ms";
      lat.appendChild(el("span", "latency-val mono", latVal));
      row.appendChild(lat);

      row.addEventListener("click", () => {
        state.selectedStepIndex = step.step_index;
        renderTimeline();
        renderInspector(step);
      });
      pane.appendChild(row);
    }
  }

  function renderInspector(step) {
    const pane = document.getElementById("inspector-pane");
    clear(pane);
    if (!step) {
      pane.appendChild(el("div", "empty", "Click a step to inspect its details."));
      return;
    }

    const top = el("div", "run-item-top");
    const title = el("strong", null, "Step #" + step.step_index + " — " + step.name);
    top.appendChild(title);
    top.appendChild(el("span", kindClass(step.kind), step.kind));
    pane.appendChild(top);

    const meta = el("div", "stats-row");
    const stepDur = "Duration: " + Number(step.duration_ms || 0).toFixed(2) + " ms";
    meta.appendChild(el("div", "stat-pill", stepDur));
    meta.appendChild(el("div", "stat-pill", "Replayed: " + (step.replayed ? "yes" : "no")));
    if (step.tokens) {
      const stepTok =
        "Tokens: " + step.tokens.total_tokens +
        " ($" + Number(step.tokens.cost_usd || 0).toFixed(5) + ")";
      meta.appendChild(el("div", "stat-pill", stepTok));
    }
    pane.appendChild(meta);

    if (step.error) {
      const prefix = step.error_type ? step.error_type + ": " : "";
      pane.appendChild(el("div", "error-banner", prefix + step.error));
    }

    const sections = [
      ["Input", step.input_data],
      ["Output", step.output_data],
      ["State Snapshot", step.state_snapshot],
      ["Metadata", step.metadata],
    ];
    for (const [label, value] of sections) {
      pane.appendChild(el("div", "section-title", label));
      pane.appendChild(el("pre", "json-pre mono", formatJson(value)));
    }
  }

  async function selectRun(runId) {
    state.selectedRunId = runId;
    renderRunList();
    try {
      const run = await fetchJson("/api/runs/" + encodeURIComponent(runId));
      state.activeRun = run;
      state.selectedStepIndex = run.steps && run.steps.length > 0 ? run.steps[0].step_index : null;
      renderRunHeader(run);
      renderTimeline();
      renderInspector(run.steps && run.steps.length > 0 ? run.steps[0] : null);
    } catch (err) {
      const header = document.getElementById("run-header");
      clear(header);
      header.appendChild(el("div", "error-banner", "Failed to load run: " + err.message));
    }
  }

  async function loadRuns() {
    try {
      const data = await fetchJson("/api/runs?limit=100");
      state.runs = Array.isArray(data.runs) ? data.runs : [];
      renderRunList();
      populateDiffSelectors();
      if (!state.selectedRunId && state.runs.length > 0) {
        await selectRun(state.runs[0].run_id);
      }
    } catch (err) {
      const list = document.getElementById("run-list");
      clear(list);
      list.appendChild(el("div", "error-banner", "Failed to load runs: " + err.message));
    }
  }

  async function runDiff() {
    const a = document.getElementById("diff-a").value;
    const b = document.getElementById("diff-b").value;
    const body = document.getElementById("diff-body");
    clear(body);
    if (!a || !b) {
      body.appendChild(el("div", "empty", "Select both Run A and Run B."));
      return;
    }
    try {
      const diff = await fetchJson(
        "/api/diff?a=" + encodeURIComponent(a) + "&b=" + encodeURIComponent(b)
      );
      const summary = el("div", "diff-card");
      const verdict = diff.identical
        ? "Runs are identical across all steps."
        : "First diverging step: #" + diff.first_diverging_step;
      summary.appendChild(el("strong", null, verdict));
      const stats = el("div", "stats-row");
      const tokDelta = "Token delta: " + (diff.token_delta >= 0 ? "+" : "") + diff.token_delta;
      const costDelta = "Cost delta: $" + Number(diff.cost_delta_usd || 0).toFixed(5);
      const durDelta = "Duration delta: " + Number(diff.duration_delta_ms || 0).toFixed(1) + " ms";
      stats.appendChild(el("div", "stat-pill", tokDelta));
      stats.appendChild(el("div", "stat-pill", costDelta));
      stats.appendChild(el("div", "stat-pill", durDelta));
      summary.appendChild(stats);
      body.appendChild(summary);

      for (const sd of diff.step_diffs || []) {
        const isFirst = sd.step_index === diff.first_diverging_step;
        const card = el("div", "diff-card" + (isFirst ? " first-div" : ""));
        const top = el("div", "run-item-top");
        const label =
          "Step #" + sd.step_index +
          " — A: " + (sd.step_a_name || "(none)") +
          " | B: " + (sd.step_b_name || "(none)");
        top.appendChild(el("strong", null, label));
        top.appendChild(el("span", "badge badge-" + sd.status, sd.status));
        card.appendChild(top);

        if (Array.isArray(sd.changes) && sd.changes.length > 0) {
          for (const ch of sd.changes) {
            card.appendChild(el("div", "section-title", ch.field));
            const grid = el("div", "diff-grid");
            grid.appendChild(el("pre", "json-pre mono", "A: " + formatJson(ch.before)));
            grid.appendChild(el("pre", "json-pre mono", "B: " + formatJson(ch.after)));
            card.appendChild(grid);
          }
        }
        body.appendChild(card);
      }
    } catch (err) {
      body.appendChild(el("div", "error-banner", "Diff failed: " + err.message));
    }
  }

  document.getElementById("tab-timeline").addEventListener("click", () => {
    document.getElementById("tab-timeline").classList.add("active");
    document.getElementById("tab-diff").classList.remove("active");
    document.getElementById("view-timeline").classList.add("active");
    document.getElementById("view-diff").classList.remove("active");
  });

  document.getElementById("tab-diff").addEventListener("click", () => {
    document.getElementById("tab-diff").classList.add("active");
    document.getElementById("tab-timeline").classList.remove("active");
    document.getElementById("view-diff").classList.add("active");
    document.getElementById("view-timeline").classList.remove("active");
  });

  document.getElementById("btn-theme").addEventListener("click", () => {
    const root = document.documentElement;
    const current = root.getAttribute("data-theme");
    root.setAttribute("data-theme", current === "light" ? "dark" : "light");
  });

  document.getElementById("btn-refresh").addEventListener("click", () => loadRuns());
  document.getElementById("btn-compare").addEventListener("click", () => runDiff());

  document.getElementById("run-search").addEventListener("input", (e) => {
    state.runQuery = e.target.value || "";
    renderRunList();
  });

  document.getElementById("step-search").addEventListener("input", (e) => {
    state.stepQuery = e.target.value || "";
    renderTimeline();
  });

  for (const btn of document.querySelectorAll(".filter-bar [data-kind]")) {
    btn.addEventListener("click", () => {
      for (const b of document.querySelectorAll(".filter-bar [data-kind]")) {
        b.classList.remove("active");
      }
      btn.classList.add("active");
      state.kindFilter = btn.getAttribute("data-kind") || "all";
      renderTimeline();
    });
  }

  loadRuns();
})();
</script>
</body>
</html>
"""


def render_web_ui_html() -> str:
    """Return the self-contained, offline HTML document for the local Web UI."""
    return _WEB_UI_HTML
