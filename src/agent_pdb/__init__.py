"""agent-pdb: pdb for AI agents.

Record, inspect, diff, and time-travel replay any agent run.
"""

from agent_pdb.checker import Checker, ContractLoadError, check_run, check_runs, load_contract
from agent_pdb.config import ConfigError, find_config_file, load_config, resolve_db_path
from agent_pdb.diff import DiffEngine, diff_runs
from agent_pdb.models import (
    AgentPdbConfig,
    CheckContract,
    CheckResult,
    CheckViolation,
    FieldChange,
    RunDiff,
    RunRecord,
    RunStatus,
    StepDiff,
    StepKind,
    StepRecord,
    TokenUsage,
    safe_serialize,
)
from agent_pdb.recorder import (
    AgentSession,
    ReplayedStepError,
    extract_token_usage,
    get_current_session,
    ollama_chat,
    trace_agent,
    trace_llm,
    trace_tool,
    wrap_anthropic_client,
    wrap_gemini_client,
    wrap_openai_client,
)
from agent_pdb.redactor import Redactor
from agent_pdb.replay import ReplayContext, ReplayEngine, ReplayError
from agent_pdb.store import RunNotFoundError, TraceStore, TraceStoreError

__version__ = "0.1.0"

__all__ = [
    "AgentPdbConfig",
    "AgentSession",
    "CheckContract",
    "CheckResult",
    "CheckViolation",
    "Checker",
    "ConfigError",
    "ContractLoadError",
    "DiffEngine",
    "FieldChange",
    "Redactor",
    "ReplayContext",
    "ReplayEngine",
    "ReplayError",
    "ReplayedStepError",
    "RunDiff",
    "RunNotFoundError",
    "RunRecord",
    "RunStatus",
    "StepDiff",
    "StepKind",
    "StepRecord",
    "TokenUsage",
    "TraceStore",
    "TraceStoreError",
    "__version__",
    "check_run",
    "check_runs",
    "diff_runs",
    "extract_token_usage",
    "find_config_file",
    "get_current_session",
    "load_config",
    "load_contract",
    "ollama_chat",
    "resolve_db_path",
    "safe_serialize",
    "trace_agent",
    "trace_llm",
    "trace_tool",
    "wrap_anthropic_client",
    "wrap_gemini_client",
    "wrap_openai_client",
]
