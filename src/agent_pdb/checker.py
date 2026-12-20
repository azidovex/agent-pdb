"""Contract evaluation and CI regression checking for recorded agent runs."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_pdb.config import find_config_file
from agent_pdb.models import (
    CheckContract,
    CheckResult,
    CheckViolation,
    RunRecord,
    StepKind,
)


class ContractLoadError(Exception):
    """Raised when a check contract file cannot be read, parsed, or validated."""


def check_run(run: RunRecord, contract: CheckContract) -> CheckResult:
    """Evaluate a :class:`CheckContract` against a single :class:`RunRecord`.

    Checks allowed statuses, step/duration/token/cost budgets, required tools,
    and forbidden tools.

    Args:
        run: The recorded agent run to evaluate.
        contract: Behavioral and resource contract rules.

    Returns:
        :class:`CheckResult` with ``passed=True`` when zero violations occurred.
    """
    violations: list[CheckViolation] = []

    if run.status not in contract.allowed_statuses:
        allowed_names = [s.value for s in contract.allowed_statuses]
        violations.append(
            CheckViolation(
                rule="allowed_statuses",
                expected=allowed_names,
                actual=run.status.value,
                message=(
                    f"Run status '{run.status.value}' is not in allowed statuses {allowed_names}."
                ),
            )
        )

    actual_steps = len(run.steps) if run.steps else run.total_steps
    if contract.max_steps is not None and actual_steps > contract.max_steps:
        violations.append(
            CheckViolation(
                rule="max_steps",
                expected=contract.max_steps,
                actual=actual_steps,
                message=(
                    f"Run executed {actual_steps} steps, exceeding max_steps={contract.max_steps}."
                ),
            )
        )

    if contract.max_duration_ms is not None and run.duration_ms > contract.max_duration_ms:
        violations.append(
            CheckViolation(
                rule="max_duration_ms",
                expected=contract.max_duration_ms,
                actual=run.duration_ms,
                message=(
                    f"Run duration {run.duration_ms:.2f}ms exceeded "
                    f"max_duration_ms={contract.max_duration_ms:.2f}ms."
                ),
            )
        )

    actual_tokens = (
        run.total_tokens
        if run.total_tokens > 0 or not run.steps
        else sum(s.tokens.total_tokens for s in run.steps if s.tokens)
    )
    if contract.max_tokens is not None and actual_tokens > contract.max_tokens:
        violations.append(
            CheckViolation(
                rule="max_tokens",
                expected=contract.max_tokens,
                actual=actual_tokens,
                message=(
                    f"Run consumed {actual_tokens} tokens, exceeding "
                    f"max_tokens={contract.max_tokens}."
                ),
            )
        )

    actual_cost = (
        run.total_cost_usd
        if run.total_cost_usd > 0.0 or not run.steps
        else sum(s.tokens.cost_usd for s in run.steps if s.tokens)
    )
    if contract.max_cost_usd is not None and actual_cost > contract.max_cost_usd:
        violations.append(
            CheckViolation(
                rule="max_cost_usd",
                expected=contract.max_cost_usd,
                actual=actual_cost,
                message=(
                    f"Run cost ${actual_cost:.6f} exceeded "
                    f"max_cost_usd=${contract.max_cost_usd:.6f}."
                ),
            )
        )

    observed_tools = {step.name for step in run.steps if step.kind == StepKind.TOOL}

    for required_tool in contract.required_tools:
        if required_tool not in observed_tools:
            violations.append(
                CheckViolation(
                    rule="required_tools",
                    expected=required_tool,
                    actual=sorted(observed_tools),
                    message=f"Required tool '{required_tool}' was never invoked in the run.",
                )
            )

    for forbidden_tool in contract.forbidden_tools:
        if forbidden_tool in observed_tools:
            violations.append(
                CheckViolation(
                    rule="forbidden_tools",
                    expected=f"not {forbidden_tool}",
                    actual=forbidden_tool,
                    message=f"Forbidden tool '{forbidden_tool}' was invoked during the run.",
                )
            )

    return CheckResult(
        run_id=run.run_id,
        passed=len(violations) == 0,
        violations=violations,
    )


def check_runs(runs: Sequence[RunRecord], contract: CheckContract) -> list[CheckResult]:
    """Evaluate a :class:`CheckContract` against a sequence of runs.

    Args:
        runs: Sequence of :class:`RunRecord` objects to check.
        contract: Contract rules applied to every run.

    Returns:
        List of :class:`CheckResult` objects in the same order as ``runs``.
    """
    return [check_run(run, contract) for run in runs]


def _extract_contract_dict(raw: dict[str, Any], *, from_config_file: bool) -> dict[str, Any]:
    """Extract contract fields from a parsed TOML or JSON dictionary."""
    for section_key in ("check", "contract"):
        section = raw.get(section_key)
        if isinstance(section, dict):
            return dict(section)

    if from_config_file:
        valid_fields = set(CheckContract.model_fields.keys())
        return {key: value for key, value in raw.items() if key in valid_fields}

    return dict(raw)


def load_contract(
    path: Path | str | None = None,
    *,
    base_dir: Path | str | None = None,
) -> CheckContract:
    """Load a :class:`CheckContract` from a TOML/JSON file or ``.agent-pdb.toml``.

    Args:
        path: Explicit path to a ``.toml`` or ``.json`` contract file. If ``None``,
            searches upward from ``base_dir`` for ``.agent-pdb.toml`` and reads its
            ``[check]`` or ``[contract]`` table (returning default rules if absent).
        base_dir: Starting directory for ``.agent-pdb.toml`` discovery when ``path`` is ``None``.

    Returns:
        Validated :class:`CheckContract` instance.

    Raises:
        ContractLoadError: If an explicit file is missing, unreadable, malformed, or invalid.
    """
    from_config = False
    target: Path | None
    if path is not None:
        target = Path(path)
        if not target.is_file():
            raise ContractLoadError(f"Contract file not found: {target}")
    else:
        target = find_config_file(base_dir)
        if target is None:
            return CheckContract()
        from_config = True

    suffix = target.suffix.lower()
    try:
        raw_text = target.read_text(encoding="utf-8")
        parsed = json.loads(raw_text) if suffix == ".json" else tomllib.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ContractLoadError(f"Failed to parse contract file '{target}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ContractLoadError(f"Contract file '{target}' must contain a top-level object/table.")

    contract_data = _extract_contract_dict(parsed, from_config_file=from_config)
    try:
        return CheckContract.model_validate(contract_data)
    except ValidationError as exc:
        raise ContractLoadError(f"Invalid contract rules in '{target}': {exc}") from exc


class Checker:
    """Object-oriented facade for evaluating :class:`CheckContract` rules."""

    def __init__(self, contract: CheckContract) -> None:
        """Initialize the checker with a :class:`CheckContract`."""
        self._contract = contract

    @property
    def contract(self) -> CheckContract:
        """Return the configured :class:`CheckContract`."""
        return self._contract

    def check(self, run: RunRecord) -> CheckResult:
        """Evaluate this checker's contract against ``run``."""
        return check_run(run, self._contract)

    def check_many(self, runs: Sequence[RunRecord]) -> list[CheckResult]:
        """Evaluate this checker's contract against every run in ``runs``."""
        return check_runs(runs, self._contract)
