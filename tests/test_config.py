"""Unit tests for agent_pdb.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_pdb.config import (
    CONFIG_FILENAME,
    ConfigError,
    find_config_file,
    load_config,
    resolve_db_path,
)
from agent_pdb.models import AgentPdbConfig


def test_find_config_file_searches_upward_and_from_file(tmp_path: Path) -> None:
    """find_config_file locates .agent-pdb.toml in parent dirs and handles file paths."""
    cfg_file = tmp_path / CONFIG_FILENAME
    cfg_file.write_text('trace_dir = ".traces"\n', encoding="utf-8")

    nested_dir = tmp_path / "a" / "b" / "c"
    nested_dir.mkdir(parents=True)
    nested_file = nested_dir / "agent.py"
    nested_file.write_text("# agent\n", encoding="utf-8")

    assert find_config_file(nested_dir) == cfg_file.resolve()
    assert find_config_file(nested_file) == cfg_file.resolve()


def test_find_config_file_returns_none_when_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """find_config_file returns None when no config exists in the directory hierarchy."""
    isolated = tmp_path / "empty"
    isolated.mkdir()
    # Ensure CWD fallback also works
    monkeypatch.chdir(isolated)
    # Only assert None if no ancestor on the host happens to have .agent-pdb.toml
    result = find_config_file(isolated)
    if result is not None:
        assert result.name == CONFIG_FILENAME
    else:
        assert find_config_file() is None


def test_load_config_top_level_and_section_tables(tmp_path: Path) -> None:
    """load_config supports top-level keys, [agent_pdb], and [agent-pdb] tables."""
    top_level = tmp_path / "top.toml"
    top_level.write_text(
        """
trace_dir = "custom_traces"
db_name = "app.sqlite"
redact_secrets = false
default_port = 9100

[check]
max_steps = 10
""",
        encoding="utf-8",
    )
    cfg_top = load_config(top_level)
    assert cfg_top.trace_dir == "custom_traces"
    assert cfg_top.db_name == "app.sqlite"
    assert cfg_top.redact_secrets is False
    assert cfg_top.default_port == 9100

    underscore_sec = tmp_path / "underscore.toml"
    underscore_sec.write_text(
        """
[agent_pdb]
trace_dir = "u_traces"
custom_redaction_patterns = ["SECRET_[0-9]+"]
""",
        encoding="utf-8",
    )
    cfg_u = load_config(underscore_sec)
    assert cfg_u.trace_dir == "u_traces"
    assert cfg_u.custom_redaction_patterns == ["SECRET_[0-9]+"]

    hyphen_sec = tmp_path / "hyphen.toml"
    hyphen_sec.write_text(
        """
[agent-pdb]
default_host = "127.0.0.1"
default_port = 8888
""",
        encoding="utf-8",
    )
    cfg_h = load_config(hyphen_sec)
    assert cfg_h.default_port == 8888


def test_load_config_discovers_via_base_dir_or_returns_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_config discovers .agent-pdb.toml via base_dir or returns default config."""
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / CONFIG_FILENAME).write_text('db_name = "discovered.sqlite"\n', encoding="utf-8")

    discovered = load_config(base_dir=project_dir)
    assert discovered.db_name == "discovered.sqlite"

    monkeypatch.setattr("agent_pdb.config.find_config_file", lambda _start=None: None)
    default_cfg = load_config(base_dir=tmp_path)
    assert default_cfg == AgentPdbConfig()


def test_load_config_errors(tmp_path: Path) -> None:
    """Missing explicit file, malformed TOML, invalid UTF-8, and bad schema raise ConfigError."""
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("trace_dir = [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Failed to parse"):
        load_config(bad_toml)

    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ConfigError, match="Failed to parse"):
        load_config(bad_utf8)

    invalid_val = tmp_path / "invalid.toml"
    invalid_val.write_text("[agent_pdb]\ndefault_port = 99999\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        load_config(invalid_val)


def test_resolve_db_path_relative_and_absolute(tmp_path: Path) -> None:
    """resolve_db_path resolves relative paths against base_dir and keeps absolute paths."""
    rel_cfg = AgentPdbConfig(trace_dir=".agent_pdb", db_name="local.sqlite")
    resolved_rel = resolve_db_path(rel_cfg, base_dir=tmp_path)
    assert resolved_rel == (tmp_path / ".agent_pdb" / "local.sqlite").resolve()

    abs_dir = tmp_path / "abs_store"
    abs_cfg = AgentPdbConfig(trace_dir=str(abs_dir), db_name="prod.sqlite")
    resolved_abs = resolve_db_path(abs_cfg, base_dir=tmp_path / "other")
    assert resolved_abs == (abs_dir / "prod.sqlite").resolve()

    # Without explicit config, discovers from base_dir
    (tmp_path / CONFIG_FILENAME).write_text('db_name = "auto.sqlite"\n', encoding="utf-8")
    assert resolve_db_path(base_dir=tmp_path) == (tmp_path / ".agent_pdb" / "auto.sqlite").resolve()
