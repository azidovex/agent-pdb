"""Unit tests for agent_pdb.checker."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from agent_pdb.checker import Checker, ContractLoadError, check_run, check_runs, load_contract
from agent_pdb.config import CONFIG_FILENAME
from agent_pdb.models import CheckContract, RunRecord, RunStatus, StepKind, StepRecord, TokenUsage


def test_check_run_passes_at_exact_boundaries(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Values equal to max_* limits pass; only strictly exceeding fails."""
    steps = [
        make_step(
            step_index=1,
            kind=StepKind.LLM,
            name="gpt-4o",
            tokens=TokenUsage(prompt_tokens=60, completion_tokens=40, cost_usd=0.05),
        ),
        make_step(step_index=2, kind=StepKind.TOOL, name="search_docs"),
    ]
    run = make_run(
        status=RunStatus.COMPLETED,
        duration_ms=500.0,
        steps=steps,
    )
    contract = CheckContract(
        max_steps=2,
        max_duration_ms=500.0,
        max_tokens=100,
        max_cost_usd=0.05,
        required_tools=["search_docs"],
        forbidden_tools=["delete_db"],
        allowed_statuses=[RunStatus.COMPLETED],
    )
    result = check_run(run, contract)
    assert result.passed is True
    assert result.violations == []
    assert result.run_id == run.run_id


def test_check_run_reports_all_violation_types(
    make_run: Callable[..., RunRecord],
    make_step: Callable[..., StepRecord],
) -> None:
    """Status, step/duration/token/cost budgets, required_tools, and forbidden_tools all fire."""
    steps = [
        make_step(
            step_index=1,
            kind=StepKind.LLM,
            name="gpt-4o",
            tokens=TokenUsage(prompt_tokens=300, completion_tokens=200, cost_usd=0.50),
        ),
        make_step(step_index=2, kind=StepKind.TOOL, name="drop_table"),
        make_step(step_index=3, kind=StepKind.TOOL, name="other_tool"),
    ]
    # Also test fallback computation when total_tokens/total_cost_usd on run are 0
    run = make_run(
        run_id="run-bad",
        status=RunStatus.FAILED,
        duration_ms=1500.0,
        steps=steps,
    ).model_copy(update={"total_tokens": 0, "total_cost_usd": 0.0})

    contract = CheckContract(
        max_steps=2,
        max_duration_ms=1000.0,
        max_tokens=400,
        max_cost_usd=0.25,
        required_tools=["verify_user"],
        forbidden_tools=["drop_table"],
        allowed_statuses=[RunStatus.COMPLETED, RunStatus.REPLAYED],
    )
    result = check_run(run, contract)
    assert result.passed is False
    rules = {v.rule for v in result.violations}
    assert rules == {
        "allowed_statuses",
        "max_steps",
        "max_duration_ms",
        "max_tokens",
        "max_cost_usd",
        "required_tools",
        "forbidden_tools",
    }


def test_checker_facade_and_check_runs(make_run: Callable[..., RunRecord]) -> None:
    """Checker facade and check_runs evaluate multiple runs preserving order."""
    contract = CheckContract(max_steps=5)
    checker = Checker(contract)
    assert checker.contract == contract

    r1 = make_run(run_id="r1", status=RunStatus.COMPLETED)
    r2 = make_run(run_id="r2", status=RunStatus.FAILED)
    results = checker.check_many([r1, r2])
    assert [r.run_id for r in results] == ["r1", "r2"]
    assert [r.passed for r in results] == [True, False]
    assert checker.check(r1).passed is True
    assert len(check_runs([r1, r2], contract)) == 2


def test_load_contract_toml_json_and_config_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_contract parses TOML, JSON, [check]/[contract] tables, and .agent-pdb.toml."""
    json_path = tmp_path / "contract.json"
    json_path.write_text(
        '{"max_steps": 8, "max_cost_usd": 0.1, "forbidden_tools": ["rm_rf"]}',
        encoding="utf-8",
    )
    c_json = load_contract(json_path)
    assert c_json.max_steps == 8
    assert c_json.max_cost_usd == pytest.approx(0.1)
    assert c_json.forbidden_tools == ["rm_rf"]

    toml_path = tmp_path / "contract.toml"
    toml_path.write_text(
        """
[contract]
max_tokens = 2500
required_tools = ["search"]
""",
        encoding="utf-8",
    )
    c_toml = load_contract(toml_path)
    assert c_toml.max_tokens == 2500
    assert c_toml.required_tools == ["search"]

    # Auto-discovery from .agent-pdb.toml with [check] section
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / CONFIG_FILENAME).write_text(
        """
trace_dir = ".agent_pdb"

[check]
max_steps = 12
""",
        encoding="utf-8",
    )
    c_disc = load_contract(base_dir=proj)
    assert c_disc.max_steps == 12

    # Auto-discovery from .agent-pdb.toml with top-level contract keys
    proj2 = tmp_path / "proj2"
    proj2.mkdir()
    (proj2 / CONFIG_FILENAME).write_text(
        """
trace_dir = ".agent_pdb"
max_steps = 6
""",
        encoding="utf-8",
    )
    assert load_contract(base_dir=proj2).max_steps == 6

    # No config found -> default CheckContract
    monkeypatch.setattr("agent_pdb.checker.find_config_file", lambda _start=None: None)
    assert load_contract(base_dir=tmp_path) == CheckContract()


def test_load_contract_errors(tmp_path: Path) -> None:
    """Missing, malformed, non-object JSON, or invalid contract files raise ContractLoadError."""
    with pytest.raises(ContractLoadError, match="not found"):
        load_contract(tmp_path / "nope.toml")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="Failed to parse"):
        load_contract(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="top-level object"):
        load_contract(list_json)

    invalid_rules = tmp_path / "invalid.toml"
    invalid_rules.write_text("max_steps = -5\n", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="Invalid contract"):
        load_contract(invalid_rules)
