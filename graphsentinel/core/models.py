"""Run, execution, and step records shared by the engine and storage.

Budget policy and the run ledger live in ``graphsentinel.core.budget``.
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
