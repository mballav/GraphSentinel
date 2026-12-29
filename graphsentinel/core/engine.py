"""Framework-neutral step coordinator.

``SentinelEngine`` is the layer that talks to ``StorageBackend``,
``CausalGraphTracker``, and an optional ``BudgetTracker``. Adapters call
``before_step`` and ``after_step``; they do not touch storage themselves.

Modes:

* ``LIVE`` runs a node on a cache miss or when it is in the invalidation set,
  and replays a hit otherwise.
* ``REPLAY_EXACT`` replays every clean cache hit and refuses to call a node.
* ``PARTIAL_REEXEC`` re-executes the invalidation set and replays every other
  node that already has an artifact.

When a budget is configured, a cache miss is reserved before the node runs.
``RUN_DEGRADED`` exposes ``degrade_level`` on the step's ``BudgetGuard``.
``PRUNE_SKIP`` skips the node. If synthesis later runs, the run is marked
``PARTIAL``.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from graphsentinel.core.budget import BudgetAction, BudgetPolicy, BudgetTracker
from graphsentinel.core.hashing import CausalGraphTracker, canonical_json, compute_input_hash
from graphsentinel.core.models import (
    ExecutionMode,
    MemoizedArtifact,
    NodeExecutionRecord,
    NodeStatus,
    RunRecord,
    StepAction,
    StepDecision,
)
from graphsentinel.core.storage import StorageBackend


class ReplayUnavailable(Exception):
    """Exact or partial replay cannot reproduce this node from storage."""

    def __init__(self, node_id: str, reason: str) -> None:
        super().__init__(f"{node_id}: {reason}")
        self.node_id = node_id
        self.reason = reason


class BudgetGuard:
    """Budget handle visible to the node that is currently executing."""

    def __init__(
        self,
        *,
        node_id: str,
        action: BudgetAction,
        degrade_level: int,
        reserved_tokens: int,
        reserved_cost_usd: float,
    ) -> None:
        self.node_id = node_id
        self.action = action
        self.degrade_level = degrade_level
        self.reserved_tokens = reserved_tokens
        self.reserved_cost_usd = reserved_cost_usd
        self.reported_tokens: int | None = None
        self.reported_cost_usd: float | None = None

    def report_usage(self, *, tokens: int, cost_usd: float) -> None:
        """Record the tokens and cost this node actually consumed."""

        self.reported_tokens = tokens
        self.reported_cost_usd = cost_usd

    def scale(self, value: int) -> int:
        """Shrink a step parameter such as ``max_tokens`` or retrieval ``top_k``.

        Level 0 keeps ``value``. Level 1 halves it. Level 2 quarters it.
        The result is at least 1.
        """

        if value < 1:
            raise ValueError("value must be a positive integer")
        if self.degrade_level <= 0:
            return value
        if self.degrade_level == 1:
            return max(1, value // 2)
        return max(1, value // 4)


_CURRENT_GUARD: ContextVar[BudgetGuard | None] = ContextVar(
    "graphsentinel_budget_guard",
    default=None,
)


def current_budget_guard() -> BudgetGuard | None:
    """Return the budget handle for the node that is executing, if any."""

    return _CURRENT_GUARD.get()


def bind_budget_guard(guard: BudgetGuard | None) -> Any:
    """Install ``guard`` for the current context and return a reset token."""

    return _CURRENT_GUARD.set(guard)


def reset_budget_guard(token: Any) -> None:
    """Restore the budget handle that was active before ``bind_budget_guard``."""

    _CURRENT_GUARD.reset(token)


class _PendingStep:
    def __init__(
        self,
        input_hash: str,
        upstream_ids: tuple[str, ...],
        config_version: str,
        started_at: datetime,
        *,
        is_synthesis: bool,
        reserved_tokens: int,
        reserved_cost_usd: float,
        guard: BudgetGuard | None,
    ) -> None:
        self.input_hash = input_hash
        self.upstream_ids = upstream_ids
        self.config_version = config_version
        self.started_at = started_at
        self.is_synthesis = is_synthesis
        self.reserved_tokens = reserved_tokens
        self.reserved_cost_usd = reserved_cost_usd
        self.guard = guard


def _output_hash(output: Any) -> str:
    return hashlib.sha256(canonical_json(output).encode("utf-8")).hexdigest()


class SentinelEngine:
    """Decide replay versus execution for one graph run."""

    def __init__(
        self,
        storage: StorageBackend,
        *,
        run_id: str,
        graph_id: str,
        mode: ExecutionMode | str = ExecutionMode.LIVE,
        config_version: str = "",
        context_pins: Mapping[Any, Any] | None = None,
        tracker: CausalGraphTracker | None = None,
        clock: Callable[[], datetime] | None = None,
        budget: BudgetTracker | None = None,
        budget_policy: BudgetPolicy | None = None,
    ) -> None:
        if not isinstance(config_version, str):
            raise TypeError("config_version must be a string")
        if budget is not None and budget_policy is not None:
            raise ValueError("pass budget or budget_policy, not both")
        self._storage = storage
        self.run_id = run_id
        self.graph_id = graph_id
        self._mode = ExecutionMode(mode)
        self._config_version = config_version
        self._context_pins = dict(context_pins or {})
        self._tracker = tracker or CausalGraphTracker()
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._budget = budget or (BudgetTracker(budget_policy) if budget_policy else None)
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingStep] = {}
        self._pruned = False
        self._partial = False
        self._created_at = self._clock()
        self._storage.save_run(
            RunRecord(
                run_id=run_id,
                graph_id=graph_id,
                created_at=self._created_at,
                metadata={"mode": self._mode.value, "status": "OK"},
            )
        )

    @property
    def mode(self) -> ExecutionMode:
        return self._mode

    @mode.setter
    def mode(self, value: ExecutionMode | str) -> None:
        self._mode = ExecutionMode(value)

    @property
    def storage(self) -> StorageBackend:
        return self._storage

    @property
    def tracker(self) -> CausalGraphTracker:
        return self._tracker

    @property
    def budget(self) -> BudgetTracker | None:
        return self._budget

    @property
    def partial(self) -> bool:
        """Return whether a pruned branch left the run partial."""

        return self._partial

    def invalidation_set(self) -> frozenset[str]:
        """Nodes whose cached artifacts must not be replayed."""

        return self._tracker.dirty_nodes(self.run_id)

    def invalidate(self, node_id: str) -> frozenset[str]:
        """Dirty ``node_id`` and every recorded downstream node."""

        return self._tracker.invalidate(self.run_id, node_id)

    def before_step(
        self,
        node_id: str,
        selected_inputs: Mapping[Any, Any],
        *,
        upstream_ids: Iterable[str] = (),
        config_version: str | None = None,
        context_pins: Mapping[Any, Any] | None = None,
        estimated_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        is_synthesis: bool = False,
        skippable: bool = False,
    ) -> StepDecision:
        """Choose ``REPLAY_HIT``, ``EXECUTE``, or ``PRUNE_SKIP`` for this visit.

        A stored artifact is replayed only when its ``input_hash`` matches and
        the node is outside the invalidation set. A replay does not reserve
        budget. Edges in ``upstream_ids`` replace this node's recorded parents
        so a later ``invalidate`` can walk the downstream cone.
        """

        if not isinstance(selected_inputs, Mapping):
            raise TypeError("selected_inputs must be a mapping")
        if isinstance(upstream_ids, str):
            raise TypeError("upstream_ids must be an iterable of node ids, not a string")
        version = self._config_version if config_version is None else config_version
        if not isinstance(version, str):
            raise TypeError("config_version must be a string")
        upstream = tuple(upstream_ids)
        pins = {"graph_id": self.graph_id, **self._context_pins}
        if context_pins:
            pins.update(context_pins)
        input_hash = compute_input_hash(node_id, dict(selected_inputs), version, pins)

        with self._lock:
            self._tracker.set_upstream(self.run_id, node_id, upstream)
            self._tracker.observe_input_hash(self.run_id, node_id, input_hash)
            invalidated = node_id in self._tracker.dirty_nodes(self.run_id)
            artifact = self._storage.get_artifact(input_hash)
            if artifact is not None and not invalidated:
                self._record(
                    node_id,
                    input_hash,
                    upstream,
                    NodeStatus.REPLAYED,
                    artifact.payload,
                    started_at=self._clock(),
                    finished_at=self._clock(),
                )
                self._pending.pop(node_id, None)
                return StepDecision(
                    action=StepAction.REPLAY_HIT,
                    input_hash=input_hash,
                    node_id=node_id,
                    cached_output=artifact.payload,
                )
            if self._mode is ExecutionMode.LIVE or (
                self._mode is ExecutionMode.PARTIAL_REEXEC and invalidated
            ):
                return self._admit(
                    node_id,
                    input_hash,
                    upstream,
                    version,
                    estimated_tokens=estimated_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    is_synthesis=is_synthesis,
                    skippable=skippable,
                )
            if invalidated:
                raise ReplayUnavailable(
                    node_id,
                    "exact replay cannot re-execute an invalidated node",
                )
            if self._mode is ExecutionMode.PARTIAL_REEXEC:
                raise ReplayUnavailable(
                    node_id,
                    "partial re-execution has no cached artifact for this clean node",
                )
            raise ReplayUnavailable(
                node_id,
                "exact replay has no stored artifact for this input hash",
            )

    def after_step(self, node_id: str, output: Any) -> NodeExecutionRecord:
        """Store the output of an ``EXECUTE`` decision and clear this node's dirty bit."""

        with self._lock:
            pending = self._pending.get(node_id)
            if pending is None:
                raise RuntimeError(
                    f"after_step called for {node_id!r} without an EXECUTE decision"
                )
            finished_at = self._clock()
            self._settle(node_id, pending)
            self._storage.save_artifact(
                MemoizedArtifact(
                    input_hash=pending.input_hash,
                    node_id=node_id,
                    config_version=pending.config_version,
                    payload=output,
                    created_at=finished_at,
                )
            )
            record = self._record(
                node_id,
                pending.input_hash,
                pending.upstream_ids,
                NodeStatus.COMPLETED,
                output,
                started_at=pending.started_at,
                finished_at=finished_at,
            )
            self._pending.pop(node_id, None)
            self._tracker.clear_dirty(self.run_id, [node_id])
            if pending.is_synthesis and self._pruned:
                self._mark_partial()
            return record

    def _admit(
        self,
        node_id: str,
        input_hash: str,
        upstream: tuple[str, ...],
        version: str,
        *,
        estimated_tokens: int | None,
        estimated_cost_usd: float | None,
        is_synthesis: bool,
        skippable: bool,
    ) -> StepDecision:
        guard: BudgetGuard | None = None
        degrade_level = 0
        budget_action: str | None = None
        reserved_tokens = 0
        reserved_cost = 0.0
        if self._budget is not None:
            if estimated_tokens is None or estimated_cost_usd is None:
                raise ValueError(
                    "estimated_tokens and estimated_cost_usd are required when a budget is configured"
                )
            decision = self._budget.reserve(
                node_id,
                tokens=estimated_tokens,
                cost_usd=estimated_cost_usd,
                is_synthesis=is_synthesis,
                skippable=skippable,
            )
            degrade_level = decision.degrade_level
            budget_action = decision.action.value
            if decision.action is BudgetAction.PRUNE_SKIP:
                self._pruned = True
                self._record(
                    node_id,
                    input_hash,
                    upstream,
                    NodeStatus.PRUNED,
                    {"pruned": True, "node_id": node_id},
                    started_at=self._clock(),
                    finished_at=self._clock(),
                )
                return StepDecision(
                    action=StepAction.PRUNE_SKIP,
                    input_hash=input_hash,
                    node_id=node_id,
                    degrade_level=degrade_level,
                    budget_action=budget_action,
                )
            reserved_tokens = decision.reserved_tokens
            reserved_cost = decision.reserved_cost_usd
            guard = BudgetGuard(
                node_id=node_id,
                action=decision.action,
                degrade_level=degrade_level,
                reserved_tokens=reserved_tokens,
                reserved_cost_usd=reserved_cost,
            )
        self._pending[node_id] = _PendingStep(
            input_hash=input_hash,
            upstream_ids=upstream,
            config_version=version,
            started_at=self._clock(),
            is_synthesis=is_synthesis,
            reserved_tokens=reserved_tokens,
            reserved_cost_usd=reserved_cost,
            guard=guard,
        )
        return StepDecision(
            action=StepAction.EXECUTE,
            input_hash=input_hash,
            node_id=node_id,
            degrade_level=degrade_level,
            budget_action=budget_action,
        )

    def pending_guard(self, node_id: str) -> BudgetGuard | None:
        """Return the budget handle created for an in-flight ``EXECUTE``."""

        with self._lock:
            pending = self._pending.get(node_id)
            if pending is None:
                return None
            return pending.guard

    def _settle(self, node_id: str, pending: _PendingStep) -> None:
        if self._budget is None:
            return
        tokens = pending.reserved_tokens
        cost = pending.reserved_cost_usd
        if pending.guard is not None and pending.guard.reported_tokens is not None:
            tokens = pending.guard.reported_tokens
            cost = pending.guard.reported_cost_usd or 0.0
        self._budget.record_usage(node_id, tokens=tokens, cost_usd=cost)

    def _mark_partial(self) -> None:
        self._partial = True
        self._storage.save_run(
            RunRecord(
                run_id=self.run_id,
                graph_id=self.graph_id,
                created_at=self._created_at,
                metadata={
                    "mode": self._mode.value,
                    "status": "PARTIAL",
                },
            )
        )

    def _record(
        self,
        node_id: str,
        input_hash: str,
        upstream_ids: tuple[str, ...],
        status: NodeStatus,
        output: Any,
        *,
        started_at: datetime,
        finished_at: datetime,
    ) -> NodeExecutionRecord:
        record = NodeExecutionRecord(
            run_id=self.run_id,
            node_id=node_id,
            input_hash=input_hash,
            status=status,
            upstream_ids=upstream_ids,
            output_hash=_output_hash(output),
            started_at=started_at,
            finished_at=finished_at,
        )
        self._storage.save_node_execution(record)
        return record
