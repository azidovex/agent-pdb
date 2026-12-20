"""Unit and Hypothesis property tests for agent_pdb.redactor."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_pdb.models import AgentPdbConfig, RunRecord, StepKind, StepRecord
from agent_pdb.redactor import DEFAULT_REPLACEMENT, Redactor


@pytest.mark.parametrize(
    ("label", "secret"),
    [
        ("openai_std", "sk-abcdefghijklmnopqrstuvwxyz123456"),
        ("openai_proj", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        ("anthropic", "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        ("github_ghp", "ghp_1234567890abcdefghijklmnopQRSTUV"),
        ("github_pat", "github_pat_11ABCDEFG_0123456789abcdefABCDEF"),
        ("aws_akia", "AKIAIOSFODNN7EXAMPLE"),
        ("google_aiza", "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe"),
        ("slack", "xoxb-123456789012-123456789012-abcdefABCDEF"),
        ("stripe", "".join(["sk", "_live_", "51H1234567890abcdefABCDEF"])),
        (
            "jwt",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        ),
        (
            "pem_block",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA12345\n-----END RSA PRIVATE KEY-----",
        ),
    ],
)
def test_redactor_scrubs_builtin_secret_patterns(label: str, secret: str) -> None:
    """All built-in provider keys, JWTs, and PEM blocks are completely removed."""
    redactor = Redactor()
    text = f"prefix {secret} suffix"
    redacted = redactor.redact_text(text)
    assert secret not in redacted, f"Secret '{label}' leaked in: {redacted}"
    assert DEFAULT_REPLACEMENT in redacted
    assert "prefix" in redacted
    assert "suffix" in redacted


def test_redactor_scrubs_auth_headers_urls_and_kv_pairs() -> None:
    """Bearer/Basic headers, credential URLs, and inline key=value pairs are scrubbed."""
    redactor = Redactor()

    bearer = redactor.redact_text("Authorization: Bearer my-super-secret-token-123")
    assert "my-super-secret-token-123" not in bearer
    assert "Bearer [REDACTED]" in bearer

    basic = redactor.redact_text("Authorization: Basic dXNlcjpwYXNzd29yZA==")
    assert "dXNlcjpwYXNzd29yZA==" not in basic
    assert "Basic [REDACTED]" in basic

    pg_url = redactor.redact_text("Connecting to postgres://admin:s3cr3tPass@db.internal:5432/app")
    assert "s3cr3tPass" not in pg_url
    assert "postgres://[REDACTED]@db.internal:5432/app" in pg_url

    kv = redactor.redact_text("aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
    assert "wJalrXUtnFEMI" not in kv
    assert "[REDACTED]" in kv


def test_redactor_nested_structures_sensitive_keys_and_non_mutation() -> None:
    """Nested dicts/lists/tuples/sets/frozensets are scrubbed without mutating inputs."""
    redactor = Redactor()
    original: dict[Any, Any] = {
        "api_key": "plain-value-under-sensitive-key",
        "X-Auth-Token": "header-secret",
        "my_custom_token": "tok-123",
        "safe": "hello world",
        "count": 7,
        "flag": True,
        "nothing": None,
        "nested_list": [
            {"password": "hunter2", "msg": "Bearer abcdef123456"},
            ("sk-abcdefghijklmnopqrstuvwxyz123456", 42),
        ],
        "items_set": {"ghp_1234567890abcdefghijklmnopQRSTUV", "safe_item"},
        "items_frozenset": frozenset({"AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeQe"}),
        123: "non-string-key-value",
    }
    snapshot = copy.deepcopy(original)

    redacted = redactor.redact_value(original)

    # Original input must be completely untouched
    assert original == snapshot

    assert redacted["api_key"] == DEFAULT_REPLACEMENT
    assert redacted["X-Auth-Token"] == DEFAULT_REPLACEMENT
    assert redacted["my_custom_token"] == DEFAULT_REPLACEMENT
    assert redacted["safe"] == "hello world"
    assert redacted["count"] == 7
    assert redacted["flag"] is True
    assert redacted["nothing"] is None
    assert redacted["nested_list"][0]["password"] == DEFAULT_REPLACEMENT
    assert "abcdef123456" not in redacted["nested_list"][0]["msg"]
    assert redacted["nested_list"][1] == (DEFAULT_REPLACEMENT, 42)
    assert redacted["items_set"] == {DEFAULT_REPLACEMENT, "safe_item"}
    assert redacted["items_frozenset"] == frozenset({DEFAULT_REPLACEMENT})
    assert redacted[123] == "non-string-key-value"


def test_redactor_handles_cycles_and_custom_objects() -> None:
    """Circular containers return '<circular reference>'; unknown objects pass through."""
    redactor = Redactor()
    cyclic: dict[str, Any] = {"ok": "val"}
    cyclic["self"] = cyclic
    redacted = redactor.redact_value(cyclic)
    assert redacted == {"ok": "val", "self": "<circular reference>"}

    marker = object()
    assert redactor.redact_value(marker) is marker


def test_redactor_custom_patterns_and_replacement() -> None:
    """Custom regex patterns and custom replacement tokens are honored."""
    redactor = Redactor(
        custom_patterns=[r"INTERNAL-[A-Z0-9]{6}"],
        replacement="***MASKED***",
    )
    assert redactor.replacement == "***MASKED***"
    out = redactor.redact_text("Ticket INTERNAL-AB12CD and key AKIAIOSFODNN7EXAMPLE")
    assert "INTERNAL-AB12CD" not in out
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert out.count("***MASKED***") == 2

    with pytest.raises(re.error):
        Redactor(custom_patterns=["[invalid-regex"])


def test_redactor_regression_http_urls_json_strings_dict_keys_and_backslash_replacement() -> None:
    """Regression tests for HTTP/FTP/SMTP URLs, JSON-in-string, dict keys, and backslash repl."""
    redactor = Redactor()

    # HIGH-01: HTTP/HTTPS/FTP/SMTP URL credentials
    for url in (
        "https://alice:s3cr3tPass@api.example.com/v1",
        "http://user:pw123@internal.local:8080/hook",
        "ftp://ftpuser:ftppass@files.example.com/data",
        "smtp://mailer:mailpass@smtp.example.com:587",
    ):
        scrubbed = redactor.redact_text(f"Calling {url}")
        assert "s3cr3tPass" not in scrubbed
        assert "pw123" not in scrubbed
        assert "ftppass" not in scrubbed
        assert "mailpass" not in scrubbed
        assert DEFAULT_REPLACEMENT in scrubbed

    # HIGH-02: JSON-encoded secrets inside strings
    json_str = '{"api_key": "my-inline-json-secret", "password": "json-password-99"}'
    scrubbed_json = redactor.redact_text(json_str)
    assert "my-inline-json-secret" not in scrubbed_json
    assert "json-password-99" not in scrubbed_json

    # HIGH-03: Secrets inside dictionary keys
    secret_key = "sk-proj-DictKeySecret1234567890abcdef"
    redacted_dict = redactor.redact_value({secret_key: "safe-value"})
    assert secret_key not in str(redacted_dict)
    assert DEFAULT_REPLACEMENT in redacted_dict

    # MEDIUM-03: Backslash in replacement must not crash re.sub
    bs_redactor = Redactor(custom_patterns=[r"CUSTOM-\d+"], replacement=r"\1[MASKED]\g<0>")
    out = bs_redactor.redact_text("Bearer tok123 and CUSTOM-999")
    assert "tok123" not in out
    assert "CUSTOM-999" not in out
    assert r"\1[MASKED]\g<0>" in out


def test_redactor_redact_step_and_run_non_mutating(
    make_step: Callable[..., StepRecord],
    make_run: Callable[..., RunRecord],
) -> None:
    """redact_step and redact_run scrub input, output, state, error, metadata without mutating."""
    redactor = Redactor()
    secret = "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    step = make_step(
        input_data={"headers": {"Authorization": f"Bearer {secret}"}},
        output_data={"text": f"leaked {secret}"},
        state_snapshot={"api_key": "raw-secret", "step": 1},
        error=f"Auth failed for {secret}",
        metadata={"token": "meta-secret", "ok": True},
    )
    run = make_run(
        metadata={"client_secret": "run-secret"},
        error=f"Run crashed with {secret}",
        steps=[step],
    )

    clean_run = redactor.redact_run(run)

    # Original objects are unchanged
    assert run.metadata["client_secret"] == "run-secret"
    assert secret in (run.error or "")
    assert secret in (run.steps[0].error or "")

    # Redacted copy has zero secret leakage
    dumped = clean_run.model_dump_json()
    assert secret not in dumped
    assert "raw-secret" not in dumped
    assert "meta-secret" not in dumped
    assert "run-secret" not in dumped
    assert clean_run.steps[0].state_snapshot == {"api_key": DEFAULT_REPLACEMENT, "step": 1}


# ---------------------------------------------------------------------------
# Hypothesis property-based tests
# ---------------------------------------------------------------------------


_openai_like_secret = st.from_regex(r"sk-[A-Za-z0-9]{20,32}", fullmatch=True)
_aws_like_secret = st.from_regex(r"AKIA[0-9A-Z]{16}", fullmatch=True)
_secret_strategy = st.one_of(_openai_like_secret, _aws_like_secret)


@settings(max_examples=80, deadline=None)
@given(
    prefix=st.text(max_size=20),
    secret=_secret_strategy,
    suffix=st.text(max_size=20),
)
def test_redactor_property_never_leaks_embedded_secrets_and_is_idempotent(
    prefix: str,
    secret: str,
    suffix: str,
) -> None:
    """Secrets separated by whitespace are always scrubbed and redaction is idempotent."""
    redactor = Redactor()
    text = f"{prefix} {secret} {suffix}"
    once = redactor.redact_text(text)
    twice = redactor.redact_text(once)
    assert secret not in once
    assert once == twice


def test_redactor_from_config_and_store_session_wiring(
    tmp_path: Path,
    make_step: Callable[..., StepRecord],
    make_run: Callable[..., RunRecord],
) -> None:
    """Configured extra_redaction_patterns wire into Redactor, TraceStore, and AgentSession."""
    from agent_pdb.recorder import AgentSession
    from agent_pdb.store import TraceStore

    cfg = AgentPdbConfig(
        trace_dir=str(tmp_path),
        extra_redaction_patterns=[r"INTERNAL-[A-Z0-9]{6}"],
        custom_redaction_patterns=[r"CUST-[0-9]{4}"],
    )
    redactor = Redactor.from_config(cfg)
    assert len(redactor.custom_patterns) == 2

    # Default Redactor is unaffected (no shared mutable state)
    default_redactor = Redactor()
    assert default_redactor.custom_patterns == ()
    assert default_redactor.redact_text("INTERNAL-AB12CD") == "INTERNAL-AB12CD"

    # Configured Redactor scrubs both extra and custom patterns
    scrubbed = redactor.redact_text("id=INTERNAL-AB12CD ref=CUST-9876")
    assert "INTERNAL-AB12CD" not in scrubbed
    assert "CUST-9876" not in scrubbed
    assert scrubbed.count(DEFAULT_REPLACEMENT) == 2

    # TraceStore consumes config patterns cleanly
    step = make_step(output_data={"note": "token INTERNAL-XY99ZZ and CUST-1111"})
    run = make_run(steps=[step])
    with TraceStore(tmp_path / "store.sqlite", config=cfg) as store:
        store.save_run(run)
        loaded = store.get_run(run.run_id)
    assert loaded is not None
    assert "INTERNAL-XY99ZZ" not in str(loaded.steps[0].output_data)
    assert "CUST-1111" not in str(loaded.steps[0].output_data)

    # AgentSession wires config extra_redaction_patterns into its internal TraceStore
    with AgentSession("redaction-session", config=cfg) as session:
        session.record_step(
            kind=StepKind.TOOL,
            name="lookup",
            output_data={"ticket": "INTERNAL-ZZ0011"},
        )
        run_id = session.run_id
    with TraceStore(cfg.db_path) as verify_store:
        saved = verify_store.get_run(run_id)
    assert saved is not None
    assert "INTERNAL-ZZ0011" not in str(saved.steps[0].output_data)
    assert DEFAULT_REPLACEMENT in str(saved.steps[0].output_data)
