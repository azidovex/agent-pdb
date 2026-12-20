"""Configuration loading and path resolution for agent-pdb."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_pdb.models import AgentPdbConfig

CONFIG_FILENAME = ".agent-pdb.toml"
ALT_CONFIG_FILENAME = "agent-pdb.toml"
PYPROJECT_FILENAME = "pyproject.toml"


class ConfigError(Exception):
    """Raised when an agent-pdb configuration file cannot be parsed or validated."""


def _pyproject_has_agent_pdb_section(path: Path) -> bool:
    """Return True if ``pyproject.toml`` defines ``[tool.agent-pdb]`` or ``[tool.agent_pdb]``."""
    try:
        parsed = tomllib.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return False
    tool = parsed.get("tool")
    if not isinstance(tool, dict):
        return False
    return isinstance(tool.get("agent-pdb"), dict) or isinstance(tool.get("agent_pdb"), dict)


def find_config_file(start_dir: Path | str | None = None) -> Path | None:
    """Search upward from ``start_dir`` for an agent-pdb configuration file.

    In each directory, checks ``.agent-pdb.toml``, ``agent-pdb.toml``, and
    ``pyproject.toml`` (only when it defines ``[tool.agent-pdb]`` or ``[tool.agent_pdb]``).

    Args:
        start_dir: Directory to begin searching from. Defaults to the current working directory.

    Returns:
        Resolved path to the first matching configuration file, or ``None`` if not found.
    """
    current = Path(start_dir).resolve() if start_dir is not None else Path.cwd().resolve()
    if current.is_file():
        current = current.parent

    for directory in (current, *current.parents):
        for filename in (CONFIG_FILENAME, ALT_CONFIG_FILENAME):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        pyproject = directory / PYPROJECT_FILENAME
        if pyproject.is_file() and _pyproject_has_agent_pdb_section(pyproject):
            return pyproject
    return None


def _extract_config_table(raw: dict[str, Any], *, is_pyproject: bool = False) -> dict[str, Any]:
    """Extract AgentPdbConfig fields from a parsed TOML dictionary.

    Supports ``[tool.agent-pdb]`` / ``[tool.agent_pdb]`` (for ``pyproject.toml``),
    a dedicated ``[agent_pdb]`` / ``[agent-pdb]`` table, or top-level keys,
    while ignoring unrelated sections such as ``[check]`` or ``[contract]``.
    """
    tool = raw.get("tool")
    if isinstance(tool, dict):
        for section_key in ("agent-pdb", "agent_pdb"):
            section = tool.get(section_key)
            if isinstance(section, dict):
                return dict(section)
    if is_pyproject:
        return {}

    for section_key in ("agent_pdb", "agent-pdb"):
        section = raw.get(section_key)
        if isinstance(section, dict):
            return dict(section)

    sibling_sections = {"check", "contract"}
    return {
        key: value
        for key, value in raw.items()
        if not (key in sibling_sections and isinstance(value, dict))
    }


def load_config(
    path: Path | str | None = None,
    *,
    base_dir: Path | str | None = None,
) -> AgentPdbConfig:
    """Load ``AgentPdbConfig`` from a TOML config file or return defaults.

    Discovers ``.agent-pdb.toml``, ``agent-pdb.toml``, or ``pyproject.toml``
    (with ``[tool.agent-pdb]`` / ``[tool.agent_pdb]``) when ``path`` is omitted.

    Args:
        path: Explicit path to a TOML configuration file. If provided and missing,
            raises :class:`ConfigError`.
        base_dir: Directory to start searching upward from when ``path`` is ``None``.

    Returns:
        Validated :class:`AgentPdbConfig` instance.

    Raises:
        ConfigError: If the file cannot be read, contains invalid TOML, or fails validation.
    """
    config_path: Path | None
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigError(f"Configuration file not found: {config_path}")
    else:
        config_path = find_config_file(base_dir)
        if config_path is None:
            return AgentPdbConfig()

    try:
        raw_bytes = config_path.read_bytes()
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to parse configuration file '{config_path}': {exc}") from exc

    config_data = _extract_config_table(
        parsed,
        is_pyproject=config_path.name == PYPROJECT_FILENAME,
    )
    try:
        return AgentPdbConfig.model_validate(config_data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in '{config_path}': {exc}") from exc


def resolve_db_path(
    config: AgentPdbConfig | None = None,
    *,
    base_dir: Path | str | None = None,
) -> Path:
    """Resolve the absolute filesystem path to the SQLite trace database.

    Args:
        config: Optional :class:`AgentPdbConfig`. Loads defaults/discovered config if omitted.
        base_dir: Base directory used when ``config.trace_dir`` is relative. Defaults to CWD.

    Returns:
        Resolved :class:`Path` pointing to the trace SQLite database file.
    """
    cfg = config if config is not None else load_config(base_dir=base_dir)
    db_path = cfg.db_path
    if db_path.is_absolute():
        return db_path.resolve()
    root = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
    return (root / db_path).resolve()
