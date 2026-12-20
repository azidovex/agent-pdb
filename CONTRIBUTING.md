# Contributing to agent-pdb

Thank you for your interest in contributing to **agent-pdb**! Whether you are fixing a bug, adding a new provider adapter, improving documentation, or proposing a feature, we welcome your help.

Please review our [Code of Conduct](CODE_OF_CONDUCT.md) before participating.

## Development Setup

`agent-pdb` uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible Python environment and dependency management.

### Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- Git

### Clone and Install

```bash
git clone https://github.com/azidovex/agent-pdb.git
cd agent-pdb
uv sync --all-extras --dev
```

Verify your environment works:

```bash
uv run pytest
```

## Code Quality & Testing

We enforce formatting, linting, strict static typing, and comprehensive tests on every pull request.

### Linting & Formatting (Ruff)

```bash
# Check lint rules
uv run ruff check .

# Auto-fix safe lint issues
uv run ruff check --fix .

# Check formatting
uv run ruff format --check .

# Format code
uv run ruff format .
```

### Type Checking (Mypy)

```bash
uv run mypy src tests
```

### Running Tests (Pytest)

```bash
# Run full test suite
uv run pytest

# Run with coverage report
uv run pytest --cov=agent_pdb --cov-report=term-missing
```

Run all checks together before pushing:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run pytest
```

## Pull Request Guidelines

1. **Fork & Branch**: Create a descriptive branch from `main` (e.g., `feat/anthropic-streaming` or `fix/diff-cost-rounding`).
2. **Keep PRs Focused**: One logical change per pull request makes review faster and history cleaner.
3. **Write Tests**: Add unit and/or integration tests covering new behavior or bug fixes. Ensure existing tests continue to pass without relying on live LLM API keys.
4. **Update Docs & Changelog**: Document user-facing changes in docs and update `CHANGELOG.md` under `[Unreleased]` when appropriate.
5. **Pass All Checks**: Make sure `ruff`, `mypy`, and `pytest` pass cleanly.
6. **Fill Out the PR Template**: Provide context, motivation, and how you tested your changes.

## Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/) for clear, structured history and automated changelog generation:

```text
<type>(<optional scope>): <short summary>
```

Common types:

- `feat`: A new feature (e.g., `feat(replay): support tool output mocking`)
- `fix`: A bug fix (e.g., `fix(cli): handle missing trace id gracefully`)
- `docs`: Documentation-only changes
- `test`: Adding or updating tests
- `refactor`: Code refactoring without behavioral changes
- `perf`: Performance improvements
- `chore`: Maintenance, dependencies, CI, or tooling updates

## Reporting Issues

- **Bugs**: Use the [Bug Report](https://github.com/azidovex/agent-pdb/issues/new?template=bug_report.yml) template and include a minimal reproduction.
- **Feature Requests**: Use the [Feature Request](https://github.com/azidovex/agent-pdb/issues/new?template=feature_request.yml) template.
- **Security Vulnerabilities**: Do **not** open a public issue. See [SECURITY.md](SECURITY.md) for private disclosure instructions.
