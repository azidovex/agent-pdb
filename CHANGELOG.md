# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional LangGraph callback adapter (`agent_pdb.adapters.langgraph`) that records chain/node, tool,
  and LLM callback events (including errors and token usage) into an active `AgentSession`.

## [0.1.0] - 2026-12-20

### Added

- Initial release of `agent-pdb` ("pdb for AI agents. Record, inspect, diff, and time-travel replay any agent run.").
- Local-first SQLite trace recording with structured steps, token/cost tracking, and secret redaction.
- Provider and framework instrumentation adapters (OpenAI, Anthropic, LangChain/LangGraph, and generic Python hooks).
- Interactive terminal debugger and Rich CLI (`record`, `inspect`, `diff`, `replay`, `list`, `export`, `ui`).
- Trace diffing to compare runs side-by-side across prompts, tool calls, outputs, latency, and cost.
- Time-travel replay from any recorded step with prompt/model/tool-output overrides.
- Localhost-only Web UI for visual trace exploration and diff inspection.

[Unreleased]: https://github.com/azidovex/agent-pdb/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/azidovex/agent-pdb/releases/tag/v0.1.0
