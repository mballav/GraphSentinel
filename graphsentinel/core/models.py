"""Run, execution, step, and telemetry records shared by the engine and storage.

Budget policy and the run ledger live in ``graphsentinel.core.budget``.
Side-effect receipts live in ``graphsentinel.core.effects``.
Nothing here imports a graph framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping


class NodeStatus(str, Enum):
    """Outcome of one node execution inside a run."""

    COMPLETED = "completed"
    REPLAYED = "replayed"
    INVALIDATED = "invalidated"
    PRUNED = "pruned"
    FAILED = "failed"


class ExecutionMode(str, Enum):
    """How ``SentinelEngine`` treats cache hits and the invalidation set."""

    LIVE = "LIVE"
    REPLAY_EXACT = "REPLAY_EXACT"
    PARTIAL_REEXEC = "PARTIAL_REEXEC"


class StepAction(str, Enum):
    """What the adapter should do with one node."""

    REPLAY_HIT = "REPLAY_HIT"
    EXECUTE = "EXECUTE"
    PRUNE_SKIP = "PRUNE_SKIP"


def _nonempty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One execution of a graph. ``metadata`` is caller-defined JSON."""

    run_id: str
    graph_id: str
    created_at: datetime
    metadata: dict[Any, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.run_id, "run_id")
        _nonempty(self.graph_id, "graph_id")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class NodeExecutionRecord:
    """What the core remembers about a single node inside a run.

    ``input_hash`` is the memo key for the slice, config, and pins the node
    actually ran with. ``upstream_ids`` are the nodes whose outputs formed
    that slice; storage keeps them so a tracker can be rebuilt after restart.
    """

    run_id: str
    node_id: str
    input_hash: str
    status: NodeStatus
    upstream_ids: tuple[str, ...] = ()
    output_hash: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        _nonempty(self.run_id, "run_id")
        _nonempty(self.node_id, "node_id")
        _nonempty(self.input_hash, "input_hash")
        if isinstance(self.upstream_ids, str):
            raise TypeError("upstream_ids must be an iterable of node ids, not a string")
        upstream = tuple(self.upstream_ids)
        for node_id in upstream:
            _nonempty(node_id, "upstream_ids")
        object.__setattr__(self, "upstream_ids", upstream)
        status = self.status if isinstance(self.status, NodeStatus) else NodeStatus(self.status)
        object.__setattr__(self, "status", status)
        if self.output_hash is not None:
            _nonempty(self.output_hash, "output_hash")
        for field_name, value in (
            ("started_at", self.started_at),
            ("finished_at", self.finished_at),
        ):
            if value is not None and not isinstance(value, datetime):
                raise TypeError(f"{field_name} must be a datetime or None")
        if (
            self.started_at is not None
            and self.finished_at is not None
            and self.finished_at < self.started_at
        ):
            raise ValueError("finished_at must not be earlier than started_at")
        object.__setattr__(self, "tokens", _non_negative_int(self.tokens, "tokens"))
        object.__setattr__(self, "cost_usd", _non_negative_number(self.cost_usd, "cost_usd"))
        object.__setattr__(self, "latency_ms", _non_negative_number(self.latency_ms, "latency_ms"))


@dataclass(frozen=True, slots=True)
class StepDecision:
    """Engine answer for one node visit.

    ``action`` is ``REPLAY_HIT`` when the input hash matches a stored artifact
    and the node is outside the invalidation set. ``cached_output`` is that
    artifact's payload. ``EXECUTE`` means the adapter should call the node and
    then ``after_step``.
    """

    action: StepAction
    input_hash: str
    node_id: str
    cached_output: Any = None
    degrade_level: int = 0
    budget_action: str | None = None

    def __post_init__(self) -> None:
        action = self.action if isinstance(self.action, StepAction) else StepAction(self.action)
        object.__setattr__(self, "action", action)
        _nonempty(self.input_hash, "input_hash")
        _nonempty(self.node_id, "node_id")
        if self.degrade_level not in (0, 1, 2):
            raise ValueError("degrade_level must be 0, 1, or 2")


@dataclass(frozen=True, slots=True)
class MemoizedArtifact:
    """Cached node output, addressed by ``input_hash`` across runs."""

    input_hash: str
    node_id: str
    config_version: str
    payload: Any
    created_at: datetime

    def __post_init__(self) -> None:
        _nonempty(self.input_hash, "input_hash")
        _nonempty(self.node_id, "node_id")
        if not isinstance(self.config_version, str):
            raise TypeError("config_version must be a string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")


def _non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _non_negative_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if number < 0 or number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return number


_EXECUTION_MODES = frozenset({"LIVE", "REPLAYED", "PRUNED", "FAILED"})


@dataclass(frozen=True, slots=True)
class TelemetryRecord:
    """Token, cost, and latency for one node visit or side effect.

    ``tokens``, ``cost_usd``, and ``latency_ms`` are the amounts charged on
    this visit. A ``REPLAYED`` row charges zero and keeps the original
    execution's cost and latency in the ``historical_*`` fields.
    """

    scope: str
    node_id: str
    input_hash: str
    tokens: int
    cost_usd: float
    latency_ms: float
    replayed: bool
    recorded_at: datetime
    effect_key: str | None = None
    execution_mode: str = "LIVE"
    run_id: str | None = None
    historical_tokens: int = 0
    historical_cost_usd: float = 0.0
    historical_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        _nonempty(self.scope, "scope")
        _nonempty(self.node_id, "node_id")
        _nonempty(self.input_hash, "input_hash")
        object.__setattr__(self, "tokens", _non_negative_int(self.tokens, "tokens"))
        object.__setattr__(self, "cost_usd", _non_negative_number(self.cost_usd, "cost_usd"))
        object.__setattr__(self, "latency_ms", _non_negative_number(self.latency_ms, "latency_ms"))
        if not isinstance(self.replayed, bool):
            raise TypeError("replayed must be a bool")
        if not isinstance(self.recorded_at, datetime):
            raise TypeError("recorded_at must be a datetime")
        if self.effect_key is not None:
            _nonempty(self.effect_key, "effect_key")
        if self.execution_mode not in _EXECUTION_MODES:
            raise ValueError("execution_mode must be LIVE, REPLAYED, PRUNED, or FAILED")
        if self.run_id is not None:
            _nonempty(self.run_id, "run_id")
        object.__setattr__(
            self,
            "historical_tokens",
            _non_negative_int(self.historical_tokens, "historical_tokens"),
        )
        object.__setattr__(
            self,
            "historical_cost_usd",
            _non_negative_number(self.historical_cost_usd, "historical_cost_usd"),
        )
        object.__setattr__(
            self,
            "historical_latency_ms",
            _non_negative_number(self.historical_latency_ms, "historical_latency_ms"),
        )
        if self.execution_mode == "REPLAYED" or self.replayed:
            object.__setattr__(self, "replayed", True)
            if self.execution_mode == "LIVE":
                object.__setattr__(self, "execution_mode", "REPLAYED")


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Latest per-node outcomes and budget accounting for one engine run."""

    run_id: str
    live_nodes: tuple[str, ...]
    replayed_nodes: tuple[str, ...]
    pruned_nodes: tuple[str, ...]
    failed_nodes: tuple[str, ...]
    side_effects_executed: int
    side_effects_skipped: int
    tokens_charged: int
    cost_usd_charged: float
    latency_ms: float
    tokens_saved: int
    cost_usd_saved: float
    latency_ms_saved: float

    def __post_init__(self) -> None:
        _nonempty(self.run_id, "run_id")
        object.__setattr__(self, "live_nodes", tuple(self.live_nodes))
        object.__setattr__(self, "replayed_nodes", tuple(self.replayed_nodes))
        object.__setattr__(self, "pruned_nodes", tuple(self.pruned_nodes))
        object.__setattr__(self, "failed_nodes", tuple(self.failed_nodes))
        object.__setattr__(
            self,
            "side_effects_executed",
            _non_negative_int(self.side_effects_executed, "side_effects_executed"),
        )
        object.__setattr__(
            self,
            "side_effects_skipped",
            _non_negative_int(self.side_effects_skipped, "side_effects_skipped"),
        )
        object.__setattr__(self, "tokens_charged", _non_negative_int(self.tokens_charged, "tokens_charged"))
        object.__setattr__(
            self,
            "cost_usd_charged",
            _non_negative_number(self.cost_usd_charged, "cost_usd_charged"),
        )
        object.__setattr__(self, "latency_ms", _non_negative_number(self.latency_ms, "latency_ms"))
        object.__setattr__(self, "tokens_saved", _non_negative_int(self.tokens_saved, "tokens_saved"))
        object.__setattr__(
            self,
            "cost_usd_saved",
            _non_negative_number(self.cost_usd_saved, "cost_usd_saved"),
        )
        object.__setattr__(
            self,
            "latency_ms_saved",
            _non_negative_number(self.latency_ms_saved, "latency_ms_saved"),
        )


@dataclass(frozen=True, slots=True)
class RunDiff:
    """Comparison of a baseline run against a later replay or re-execution."""

    baseline_run_id: str
    candidate_run_id: str
    live_nodes: tuple[str, ...]
    replayed_nodes: tuple[str, ...]
    pruned_nodes: tuple[str, ...]
    side_effects_skipped: int
    tokens_saved: int
    cost_usd_saved: float
    latency_ms_saved: float
    tokens_charged_delta: int
    cost_usd_charged_delta: float

    def __post_init__(self) -> None:
        _nonempty(self.baseline_run_id, "baseline_run_id")
        _nonempty(self.candidate_run_id, "candidate_run_id")
        object.__setattr__(self, "live_nodes", tuple(self.live_nodes))
        object.__setattr__(self, "replayed_nodes", tuple(self.replayed_nodes))
        object.__setattr__(self, "pruned_nodes", tuple(self.pruned_nodes))
        object.__setattr__(
            self,
            "side_effects_skipped",
            _non_negative_int(self.side_effects_skipped, "side_effects_skipped"),
        )
        object.__setattr__(self, "tokens_saved", _non_negative_int(self.tokens_saved, "tokens_saved"))
        object.__setattr__(
            self,
            "cost_usd_saved",
            _non_negative_number(self.cost_usd_saved, "cost_usd_saved"),
        )
        object.__setattr__(
            self,
            "latency_ms_saved",
            _non_negative_number(self.latency_ms_saved, "latency_ms_saved"),
        )
        if isinstance(self.tokens_charged_delta, bool) or not isinstance(self.tokens_charged_delta, int):
            raise TypeError("tokens_charged_delta must be an integer")
        if isinstance(self.cost_usd_charged_delta, bool) or not isinstance(
            self.cost_usd_charged_delta, (int, float)
        ):
            raise TypeError("cost_usd_charged_delta must be a number")
