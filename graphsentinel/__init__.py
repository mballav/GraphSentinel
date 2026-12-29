"""GraphSentinel: framework-neutral memoization for GenAI graph runs.

The engine coordinates hashing, invalidation, and storage. LangGraph and
LlamaIndex adapters are not imported here; import them from
``graphsentinel.adapters``.
"""

from graphsentinel.core import (
    INPUT_HASH_DOMAIN,
    BudgetAction,
    BudgetDecision,
    BudgetGuard,
    BudgetPolicy,
    BudgetTracker,
    CanonicalizationError,
    CausalGraphTracker,
    ExecutionMode,
    InMemoryStorage,
    MemoizedArtifact,
    NodeExecutionRecord,
    NodeStatus,
    PostgresStorage,
    ReplayUnavailable,
    RunNotFoundError,
    RunRecord,
    SentinelEngine,
    StepAction,
    StepDecision,
    StorageBackend,
    StorageError,
    canonical_json,
    compute_input_hash,
    current_budget_guard,
    from_jsonable,
    to_jsonable,
)

__version__ = "0.1.0"

__all__ = [
    "INPUT_HASH_DOMAIN",
    "BudgetAction",
    "BudgetDecision",
    "BudgetGuard",
    "BudgetPolicy",
    "BudgetTracker",
    "CanonicalizationError",
    "CausalGraphTracker",
    "ExecutionMode",
    "InMemoryStorage",
    "MemoizedArtifact",
    "NodeExecutionRecord",
    "NodeStatus",
    "PostgresStorage",
    "ReplayUnavailable",
    "RunNotFoundError",
    "RunRecord",
    "SentinelEngine",
    "StepAction",
    "StepDecision",
    "StorageBackend",
    "StorageError",
    "canonical_json",
    "compute_input_hash",
    "current_budget_guard",
    "from_jsonable",
    "to_jsonable",
]
