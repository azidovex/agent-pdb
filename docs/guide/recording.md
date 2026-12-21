# Recording Traces

`agent-pdb` records structured steps inside an `AgentSession` backed by `contextvars`, so nested and concurrent sync/async sessions stay cleanly isolated.

## Decorators (`@trace_agent`, `@trace_llm`, `@trace_tool`)

```python
from agent_pdb import AgentSession, get_current_session, trace_agent, trace_llm, trace_tool


@trace_tool(name="lookup_order")
def lookup_order(order_id: str) -> dict[str, object]:
    return {"order_id": order_id, "subtotal_usd": 120.0}


@trace_llm(name="plan_response", model="gpt-4o-mini")
def plan_response(order: dict[str, object]) -> dict[str, object]:
    return {
        "reply": f"Order {order['order_id']} is eligible.",
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 35,
            "total_tokens": 155,
            "cost_usd": 0.00018,
        },
    }


@trace_agent(name="order-assistant", tags=["support"])
def run_agent(order_id: str = "ORD-1") -> dict[str, object]:
    order = lookup_order(order_id)
    result = plan_response(order)
    session = get_current_session()
    if session is not None:
        session.snapshot({"order_id": order_id, "done": True})
    return result
```

Both sync and `async def` functions are supported seamlessly:

```python
async with AgentSession(name="async-agent") as session:
    result = await run_async_workflow()
```

### Automatic Exception Capture

If a traced tool, LLM call, or agent body raises an exception, `agent-pdb`:

1. Captures the error message and exception type on the failing `StepRecord`.
2. Marks the `RunRecord` as `status=RunStatus.FAILED` with the error summary.
3. Persists the trace to SQLite before re-raising the original exception.

## Zero-Dependency Provider Wrappers

You can instrument official SDK clients without adding any SDK dependency to `agent-pdb`:

```python
from agent_pdb import (
    ollama_chat,
    wrap_anthropic_client,
    wrap_gemini_client,
    wrap_openai_client,
)

# OpenAI-compatible client (wraps client.chat.completions.create in place)
client = wrap_openai_client(openai_client)

# Anthropic-compatible client (wraps client.messages.create in place)
client = wrap_anthropic_client(anthropic_client)

# Gemini-compatible client (wraps client.models.generate_content or client.generate_content)
client = wrap_gemini_client(gemini_client)

# Ollama chat callable (sync or async)
traced_chat = ollama_chat(my_ollama_chat_fn, name="ollama.chat")
```

All wrappers are **idempotent** — wrapping the same client twice will never double-record steps.

## Optional framework adapters

### LangGraph callback adapter

Pass the optional LangGraph callback adapter in `config={"callbacks": [...]}`. It records chain/node,
tool, and LLM start/end events (including errors and token usage) as `agent-pdb` steps. It is
duck-typed and imports no LangChain module, so `agent-pdb` keeps zero framework dependencies.

```python
from agent_pdb import AgentSession
from agent_pdb.adapters.langgraph import langgraph_callback

with AgentSession(name="research-graph") as session:
    graph.invoke(
        {"messages": [{"role": "user", "content": "hello"}]},
        config={"callbacks": [langgraph_callback()]},
    )
```

Use `LangGraphCallbackAdapter(record_chains=False)` to record only LLM and tool steps.

## Configuration (`.agent-pdb.toml`)

`load_config()` discovers `.agent-pdb.toml` in the current or parent directories:

```toml
[agent_pdb]
trace_dir = ".agent_pdb"
db_name = "traces.sqlite"
redact_secrets = true
custom_redaction_patterns = []
default_host = "127.0.0.1"
default_port = 8765
```
