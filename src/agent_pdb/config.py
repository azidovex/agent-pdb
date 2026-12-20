"""Configuration loading and path resolution for agent-pdb."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_pdb.models import AgentPdbConfig

CONFIG_FILENAME = ".agent-pdb.toml"


class ConfigError(Exception):
    """Raised when an agent-pdb configuration file cannot be parsed or validated."""


def find_config_file(start_dir: Path | str | None = None) -> Path | None:
    """Search upward from ``start_dir`` for a ``.agent-pdb.toml`` file.

    Args:
        start_dir: Directory to begin searching from. Defaults to the current working directory.

    Returns:
        Resolved path to the first matching ``.agent-pdb.toml`` file, or ``None`` if not found.
    """
    current = Path(start_dir).resolve() if start_dir is not None else Path.cwd().resolve()
    if current.is_file():
        current = current.parent

    for directory in (current, *current.parents):
        candidate = directory / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _extract_config_table(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract AgentPdbConfig fields from a parsed TOML dictionary.

    Supports either a dedicated ``[agent_pdb]`` / ``[agent-pdb]`` table or top-level keys,
    while ignoring unrelated sections such as ``[check]`` or ``[contract]``.
    """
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
    """Load ``AgentPdbConfig`` from a ``.agent-pdb.toml`` file or return defaults.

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

    config_data = _extract_config_table(parsed)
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
