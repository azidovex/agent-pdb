"""Optional LangGraph callback adapter for agent-pdb (issue #10).

LangGraph runs accept callbacks through ``config={"callbacks": [...]}``.  This
adapter translates LangChain/LangGraph callback hooks (chain/node, tool, and
LLM start/end/error events) into ``AgentSession.record_step`` calls.

It is duck-typed and imports no LangChain module, so ``agent-pdb`` keeps its
zero-framework-dependency guarantee and the adapter works with any callback
manager that accepts a plain object.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from agent_pdb.models import StepKind, TokenUsage
from agent_pdb.recorder import AgentSession, extract_token_usage, get_current_session

__all__ = ["LangGraphCallbackAdapter", "langgraph_callback"]


def _key(run_id: Any) -> str:
    """Return a stable dict key for a LangChain run id (usually a UUID)."""
    return str(run_id) if run_id is not None else ""


def _name_from_serialized(serialized: Any, default: str) -> str:
    """Best-effort display name for a LangChain serialized payload."""
    if isinstance(serialized, Mapping):
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
        identifier = serialized.get("id")
        if isinstance(identifier, (list, tuple)) and identifier:
            return str(identifier[-1])
    return default


def _token_usage_from_mapping(usage: Mapping[str, Any]) -> TokenUsage | None:
    """Build TokenUsage from the common LangChain token-usage dict shapes."""
    prompt = usage.get("prompt_tokens", usage.get("input_tokens", usage.get("prompt_token_count")))
    completion = usage.get(
        "completion_tokens", usage.get("output_tokens", usage.get("candidates_token_count"))
    )
    total = usage.get("total_tokens", usage.get("total_token_count"))
    cost = usage.get("cost_usd", usage.get("total_cost", 0.0))

    if prompt is None and completion is None and total is None:
        return None

    return TokenUsage(
        prompt_tokens=int(prompt or 0),
        completion_tokens=int(completion or 0),
        total_tokens=int(total or 0),
        cost_usd=float(cost or 0.0),
    )


def _token_usage_from_response(response: Any) -> TokenUsage | None:
    """Extract token usage from a LangChain LLMResult, if it carries one."""
    llm_output = getattr(response, "llm_output", None)
    if isinstance(llm_output, Mapping):
        usage = llm_output.get("token_usage") or llm_output.get("usage")
        if isinstance(usage, Mapping):
            parsed = _token_usage_from_mapping(usage)
            if parsed is not None:
                return parsed

    direct = extract_token_usage(response)
    if direct is not None:
        return direct

    generations = getattr(response, "generations", None) or []
    for batch in generations:
        for generation in batch:
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None) or getattr(
                generation, "usage_metadata", None
            )
            if isinstance(usage, Mapping):
                parsed = _token_usage_from_mapping(usage)
                if parsed is not None:
                    return parsed
    return None


class _PendingStart:
    __slots__ = ("clock", "input_data", "name")

    def __init__(self, clock: float, name: str, input_data: Any) -> None:
        self.clock = clock
        self.name = name
        self.input_data = input_data


class LangGraphCallbackAdapter:
    """Record LangGraph/LangChain callback events as agent-pdb steps.

    Pass an instance in LangGraph's ``config={"callbacks": [...]}`` list, or
    use :func:`langgraph_callback`.  When ``session`` is omitted, the active
    :func:`agent_pdb.get_current_session` session is used.
    """

    def __init__(
        self,
        session: AgentSession | None = None,
        *,
        record_chains: bool = True,
    ) -> None:
        self._session = session
        self._record_chains = record_chains
        self._pending: dict[str, _PendingStart] = {}

    def _current_session(self) -> AgentSession | None:
        return self._session if self._session is not None else get_current_session()

    def _begin(self, run_id: Any, name: str, input_data: Any) -> None:
        self._pending[_key(run_id)] = _PendingStart(time.perf_counter(), name, input_data)

    def _finish(
        self,
        run_id: Any,
        kind: StepKind,
        *,
        output_data: Any = None,
        error: BaseException | None = None,
        tokens: TokenUsage | None = None,
    ) -> None:
        try:
            pending = self._pending.pop(_key(run_id), None)
            session = self._current_session()
            if session is None:
                return
            if pending is None:
                pending = _PendingStart(time.perf_counter(), kind.value, None)
            duration_ms = max(0.0, (time.perf_counter() - pending.clock) * 1000.0)
            session.record_step(
                kind=kind,
                name=pending.name,
                input_data=pending.input_data,
                output_data=output_data,
                duration_ms=duration_ms,
                tokens=tokens,
                error=str(error) if error is not None else None,
                error_type=type(error).__name__ if error is not None else None,
            )
        except Exception:  # pragma: no cover - instrumentation must never break the app
            return

    # -- LLM / chat model hooks -------------------------------------------------

    def on_llm_start(
        self,
        serialized: Any = None,
        prompts: Any = None,
        *,
        run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        self._begin(run_id, _name_from_serialized(serialized, "llm"), prompts)

    def on_chat_model_start(
        self,
        serialized: Any = None,
        messages: Any = None,
        *,
        run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        self._begin(run_id, _name_from_serialized(serialized, "chat_model"), messages)

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(
            run_id,
            StepKind.LLM,
            output_data=response,
            tokens=_token_usage_from_response(response),
        )

    def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, StepKind.LLM, error=error)

    # -- Tool hooks -------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: Any = None,
        input_str: Any = None,
        *,
        run_id: Any = None,
        inputs: Any = None,
        **kwargs: Any,
    ) -> None:
        self._begin(
            run_id,
            _name_from_serialized(serialized, "tool"),
            inputs if inputs is not None else input_str,
        )

    def on_tool_end(self, output: Any = None, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, StepKind.TOOL, output_data=output)

    def on_tool_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, StepKind.TOOL, error=error)

    # -- Chain / graph node hooks ----------------------------------------------

    def on_chain_start(
        self,
        serialized: Any = None,
        inputs: Any = None,
        *,
        run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        if self._record_chains:
            self._begin(run_id, _name_from_serialized(serialized, "chain"), inputs)

    def on_chain_end(self, outputs: Any = None, *, run_id: Any = None, **kwargs: Any) -> None:
        if self._record_chains:
            self._finish(run_id, StepKind.AGENT, output_data=outputs)

    def on_chain_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        if self._record_chains:
            self._finish(run_id, StepKind.AGENT, error=error)


def langgraph_callback(
    session: AgentSession | None = None,
    *,
    record_chains: bool = True,
) -> LangGraphCallbackAdapter:
    """Return a one-line callback for LangGraph's ``config={"callbacks": [...]}``."""
    return LangGraphCallbackAdapter(session, record_chains=record_chains)
