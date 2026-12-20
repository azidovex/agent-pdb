"""Multi-step research agent (search -> summarize -> cite) with optional local Ollama support.

Run offline with deterministic local mocks (zero API keys):
    uv run python examples/research_agent.py "time-travel debugging for AI agents"

Run against a local Ollama server (requires Ollama running at http://127.0.0.1:11434):
    uv run python examples/research_agent.py --ollama --model llama3.2 "time-travel debugging"
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from typing import Any

from agent_pdb import AgentSession, get_current_session, ollama_chat, trace_llm, trace_tool

_LOCAL_CORPUS: list[dict[str, str]] = [
    {
        "id": "src-1",
        "title": "Deterministic Time-Travel Replay for Agentic Systems",
        "url": "https://example.local/papers/time-travel-replay",
        "snippet": (
            "By recording tool and LLM boundaries into a local WAL SQLite log, "
            "developers can mock steps 1..N-1 and resume live execution at step N "
            "with zero repeated side effects or API cost."
        ),
    },
    {
        "id": "src-2",
        "title": "Behavioral Regression Contracts in CI",
        "url": "https://example.local/guides/ci-contracts",
        "snippet": (
            "Enforcing step budgets, latency ceilings, token/cost caps, and "
            "required/forbidden tool invariants catches silent agent regressions before merge."
        ),
    },
    {
        "id": "src-3",
        "title": "Secret Redaction at Trace Boundaries",
        "url": "https://example.local/security/redaction",
        "snippet": (
            "Scrubbing API keys, bearer tokens, and credential URLs before SQLite "
            "persistence and export prevents accidental secret leakage."
        ),
    },
]


@trace_tool(name="search_corpus")
def search_corpus(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Search the local knowledge corpus for relevant passages."""
    terms = {word.lower() for word in query.split() if len(word) > 2}
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in _LOCAL_CORPUS:
        haystack = f"{doc['title']} {doc['snippet']}".lower()
        score = sum(1 for term in terms if term in haystack)
        scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:max_results]]


def _raw_ollama_chat(
    *,
    model: str,
    messages: list[dict[str, str]],
    host: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Call a local Ollama /api/chat endpoint using only the Python standard library."""
    payload = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    return data


_traced_ollama_chat = ollama_chat(_raw_ollama_chat, name="ollama.summarize")


@trace_llm(name="summarize_findings", model="mock-research-llm")
def summarize_mock(query: str, docs: list[dict[str, str]]) -> dict[str, Any]:
    """Deterministic offline summarizer returning structured points and token usage."""
    bullets = [f"- {doc['title']}: {doc['snippet']}" for doc in docs]
    return {
        "summary": f"Research brief for '{query}':\n" + "\n".join(bullets),
        "usage": {
            "prompt_tokens": 260,
            "completion_tokens": 95,
            "total_tokens": 355,
            "cost_usd": 0.00045,
        },
    }


@trace_tool(name="format_citations")
def format_citations(summary: str, docs: list[dict[str, str]]) -> dict[str, Any]:
    """Attach numbered Markdown citations to the research summary."""
    citations = [f"[{idx}] {doc['title']} — {doc['url']}" for idx, doc in enumerate(docs, start=1)]
    return {
        "report": f"{summary}\n\nReferences:\n" + "\n".join(citations),
        "citation_count": len(citations),
    }


def run_research_agent(
    query: str = "time-travel replay and CI contracts",
    *,
    use_ollama: bool = False,
    model: str = "llama3.2",
    ollama_host: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Execute the search -> summarize -> cite workflow."""
    session = get_current_session()
    docs = search_corpus(query)
    if session is not None:
        session.snapshot({"stage": "searched", "doc_ids": [d["id"] for d in docs]})

    if use_ollama:
        context = "\n".join(f"[{d['id']}] {d['title']}: {d['snippet']}" for d in docs)
        response = _traced_ollama_chat(
            model=model,
            host=ollama_host,
            messages=[
                {"role": "system", "content": "Summarize the provided sources concisely."},
                {"role": "user", "content": f"Query: {query}\n\nSources:\n{context}"},
            ],
        )
        summary_text = str(response.get("message", {}).get("content", "")).strip()
    else:
        summary_payload = summarize_mock(query, docs)
        summary_text = str(summary_payload["summary"])

    report = format_citations(summary_text, docs)
    if session is not None:
        session.snapshot({"stage": "cited", "citation_count": report["citation_count"]})
    return report


def main() -> None:
    """CLI entrypoint for the research agent example."""
    parser = argparse.ArgumentParser(description="Run the agent-pdb research agent example.")
    parser.add_argument(
        "query",
        nargs="?",
        default="time-travel replay and CI contracts",
        help="Research topic to investigate.",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use a local Ollama server instead of the deterministic offline mock.",
    )
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Ollama model name when --ollama is enabled (default: llama3.2).",
    )
    parser.add_argument(
        "--ollama-host",
        default="http://127.0.0.1:11434",
        help="Ollama server URL (default: http://127.0.0.1:11434).",
    )
    args = parser.parse_args()

    tags = ["research", "ollama" if args.ollama else "mock"]
    try:
        with AgentSession(name="research-agent", tags=tags) as session:
            result = run_research_agent(
                args.query,
                use_ollama=args.ollama,
                model=args.model,
                ollama_host=args.ollama_host,
            )
    except urllib.error.URLError as exc:
        print(f"Could not reach Ollama at {args.ollama_host}: {exc}")
        print("Start Ollama locally or omit --ollama to run offline.")
        raise SystemExit(1) from exc

    print(f"Recorded run: {session.run_id}\n")
    print(result["report"])


if __name__ == "__main__":
    main()
