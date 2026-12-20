"""Recursive secret redaction for agent traces, exports, and API payloads."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from agent_pdb.models import AgentPdbConfig, RunRecord, StepRecord

DEFAULT_REPLACEMENT = "[REDACTED]"

_SENSITIVE_KEY_NAMES: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "api_secret",
        "secret",
        "secret_key",
        "client_secret",
        "password",
        "passwd",
        "pwd",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer",
        "authorization",
        "private_key",
        "access_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
        "google_api_key",
        "github_token",
    }
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "private_key",
    "access_key",
    "auth_token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "authorization",
)


def _is_sensitive_key(key: str) -> bool:
    """Return True if a dictionary key name indicates a secret value."""
    normalized = key.strip().lower().replace("-", "_")
    if normalized in _SENSITIVE_KEY_NAMES:
        return True
    if normalized == "token" or normalized.endswith("_token"):
        return True
    return any(sub in normalized for sub in _SENSITIVE_KEY_SUBSTRINGS)


# Built-in regex rules: (compiled_pattern, replacement_template)
# Order matters: more specific multi-line / structured patterns run before generic patterns.
_BUILTIN_TEXT_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # PEM private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        DEFAULT_REPLACEMENT,
    ),
    # Authorization: Bearer <token> or standalone Bearer <token>
    (
        re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
        rf"\1{DEFAULT_REPLACEMENT}",
    ),
    # Authorization: Basic <base64>
    (
        re.compile(r"(?i)\b(Basic\s+)[A-Za-z0-9+/]{8,}={0,2}"),
        rf"\1{DEFAULT_REPLACEMENT}",
    ),
    # Connection strings / URLs with embedded credentials (e.g. https://user:pass@host)
    (
        re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.-]*://)([^:\s/@]*:[^@\s/]+)(@)"),
        rf"\1{DEFAULT_REPLACEMENT}\3",
    ),
    # Anthropic API keys (sk-ant-...)
    (
        re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # OpenAI project / service-account / standard keys (sk-proj-..., sk-svcacct-..., sk-...)
    (
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9\-_]{16,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # GitHub personal access / OAuth / fine-grained tokens
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    (
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # AWS access key IDs
    (
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # Google / Gemini API keys
    (
        re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # Slack tokens
    (
        re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # Stripe live/test secret or restricted keys
    (
        re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # JSON Web Tokens (JWT)
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        DEFAULT_REPLACEMENT,
    ),
    # Generic key=value / key: value pairs in strings (including JSON and aws_secret_access_key)
    (
        re.compile(
            r"(?i)(\b(?:aws_secret_access_key|api_?key|secret_?key|client_?secret|"
            r"private_?key|access_?key|access_?token|auth_?token|password|passwd|secret|token)"
            r"[\"']?\s*[:=]\s*)(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s,;}\]]+)"
        ),
        rf"\1{DEFAULT_REPLACEMENT}",
    ),
)


class Redactor:
    """Recursively scrubs secrets, tokens, and credentials from strings and Python structures.

    All operations are non-mutating: input containers are copied rather than modified in place.
    """

    def __init__(
        self,
        custom_patterns: Sequence[str] = (),
        *,
        replacement: str = DEFAULT_REPLACEMENT,
    ) -> None:
        """Initialize the redactor with built-in rules and optional custom regex patterns.

        Args:
            custom_patterns: Extra regular expression strings whose matches will be replaced.
            replacement: Replacement marker substituted for matched secrets.

        Raises:
            re.error: If any custom regex pattern fails to compile.
        """
        self._replacement = replacement
        escaped_replacement = replacement.replace("\\", r"\\")
        self._builtin_rules: list[tuple[re.Pattern[str], str]] = [
            (pattern, template.replace(DEFAULT_REPLACEMENT, escaped_replacement))
            for pattern, template in _BUILTIN_TEXT_RULES
        ]
        self._custom_patterns: list[re.Pattern[str]] = [
            re.compile(pattern) for pattern in custom_patterns
        ]

    @classmethod
    def from_config(
        cls,
        config: AgentPdbConfig,
        *,
        extra_patterns: Sequence[str] = (),
        replacement: str = DEFAULT_REPLACEMENT,
    ) -> Redactor:
        """Build a :class:`Redactor` from an :class:`AgentPdbConfig` without mutating it."""
        combined = tuple(dict.fromkeys((*config.all_redaction_patterns, *extra_patterns)))
        return cls(custom_patterns=combined, replacement=replacement)

    @property
    def replacement(self) -> str:
        """Return the replacement token used for redacted secrets."""
        return self._replacement

    @property
    def custom_patterns(self) -> tuple[re.Pattern[str], ...]:
        """Return the compiled custom regex patterns as an immutable tuple."""
        return tuple(self._custom_patterns)

    def redact_text(self, text: str) -> str:
        """Scrub all matching secret patterns from a string.

        Args:
            text: Arbitrary input string.

        Returns:
            A new string with detected secrets replaced.
        """
        result = text
        for pattern, repl in self._builtin_rules:
            result = pattern.sub(repl, result)
        for custom in self._custom_patterns:
            result = custom.sub(lambda _match: self._replacement, result)
        return result

    def _redact_impl(self, value: Any, seen: set[int]) -> Any:
        """Internal recursive redaction with cycle protection and no in-place mutation."""
        if value is None or isinstance(value, (bool, int, float)):
            return value

        if isinstance(value, str):
            return self.redact_text(value)

        obj_id = id(value)
        if obj_id in seen:
            return "<circular reference>"

        if isinstance(value, Mapping):
            seen.add(obj_id)
            try:
                redacted_dict: dict[Any, Any] = {}
                for k, v in value.items():
                    key_str = k if isinstance(k, str) else str(k)
                    clean_k: Any = self.redact_text(k) if isinstance(k, str) else k
                    if _is_sensitive_key(key_str):
                        redacted_dict[clean_k] = self._replacement
                    else:
                        redacted_dict[clean_k] = self._redact_impl(v, seen)
                return redacted_dict
            finally:
                seen.discard(obj_id)

        if isinstance(value, list):
            seen.add(obj_id)
            try:
                return [self._redact_impl(item, seen) for item in value]
            finally:
                seen.discard(obj_id)

        if isinstance(value, tuple):
            seen.add(obj_id)
            try:
                return tuple(self._redact_impl(item, seen) for item in value)
            finally:
                seen.discard(obj_id)

        if isinstance(value, set):
            seen.add(obj_id)
            try:
                return {self._redact_impl(item, seen) for item in value}
            finally:
                seen.discard(obj_id)

        if isinstance(value, frozenset):
            seen.add(obj_id)
            try:
                return frozenset(self._redact_impl(item, seen) for item in value)
            finally:
                seen.discard(obj_id)

        return value

    def redact_value(self, value: Any) -> Any:
        """Recursively redact secrets in nested dicts, lists, tuples, sets, and strings.

        Caller-supplied objects are never mutated in place.

        Args:
            value: Arbitrary Python value (primitive, string, mapping, or sequence).

        Returns:
            A new structure with sensitive keys and secret patterns redacted.
        """
        return self._redact_impl(value, set())

    def redact_step(self, step: StepRecord) -> StepRecord:
        """Return a new :class:`StepRecord` with all payload fields scrubbed."""
        return step.model_copy(
            update={
                "name": self.redact_text(step.name),
                "input_data": self.redact_value(step.input_data),
                "output_data": self.redact_value(step.output_data),
                "state_snapshot": (
                    self.redact_value(step.state_snapshot)
                    if step.state_snapshot is not None
                    else None
                ),
                "error": self.redact_text(step.error) if step.error is not None else None,
                "metadata": self.redact_value(step.metadata),
            }
        )

    def redact_run(self, run: RunRecord) -> RunRecord:
        """Return a new :class:`RunRecord` with run metadata, error, and all steps scrubbed."""
        return run.model_copy(
            update={
                "name": self.redact_text(run.name),
                "tags": [self.redact_text(tag) for tag in run.tags],
                "metadata": self.redact_value(run.metadata),
                "error": self.redact_text(run.error) if run.error is not None else None,
                "steps": [self.redact_step(step) for step in run.steps],
            }
        )
