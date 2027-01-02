"""Replay-safe side-effect registry and telemetry accounting.

External operations are keyed by ``(scope, node_id, input_hash, effect_key)``.
``scope`` is the engine ``replay_scope``, which defaults to ``run_id``. A
committed effect returns its stored receipt instead of running again, so a
retry, a ``PARTIAL_REEXEC`` visit, or a replay that still calls the node does
not repeat an API call, a DB/S3 write, or a tool invocation.

``SentinelEngine`` stores those receipts on the same ``StorageBackend`` it
uses for artifacts. ``PostgresStorage`` keeps them across process restarts.

A failed effect is rolled back: nothing is committed, charged telemetry is
left unchanged, and a later retry may execute the callable again. Replayed
receipts are audited and do not add tokens, cost, or latency to the charged
totals.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, TypeVar

from graphsentinel.core.hashing import CanonicalizationError, from_jsonable, to_jsonable
from graphsentinel.core.models import TelemetryRecord

T = TypeVar("T")


class EffectStatus(str, Enum):
    """Lifecycle of one keyed external operation."""

    PENDING = "pending"
    COMMITTED = "committed"
    FAILED = "failed"


class EffectOutcome(str, Enum):
    """What ``run_effect`` did with one call."""

    EXECUTED = "executed"
    REPLAYED = "replayed"
    ROLLED_BACK = "rolled_back"


def _nonempty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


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
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return number


def _clone_receipt(value: Any) -> Any:
    try:
        return from_jsonable(to_jsonable(value))
    except (CanonicalizationError, TypeError, ValueError):
        return value


def _persistable_receipt(value: Any) -> Any:
    """Return a JSON-stable receipt. Persisted ledgers reject other values."""

    return from_jsonable(to_jsonable(value))


EffectKey = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class SideEffectRecord:
    """One keyed external operation and its stored receipt."""

    scope: str
    node_id: str
    input_hash: str
    effect_key: str
    status: EffectStatus
    receipt: Any = None
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    estimated_tokens: int = 0
    estimated_cost_usd: float = 0.0
    actual_tokens: int | None = None
    actual_cost_usd: float | None = None

    def __post_init__(self) -> None:
        _nonempty(self.scope, "scope")
        _nonempty(self.node_id, "node_id")
        _nonempty(self.input_hash, "input_hash")
        _nonempty(self.effect_key, "effect_key")
        status = self.status if isinstance(self.status, EffectStatus) else EffectStatus(self.status)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "tokens", _non_negative_int(self.tokens, "tokens"))
        object.__setattr__(self, "cost_usd", _non_negative_number(self.cost_usd, "cost_usd"))
        object.__setattr__(self, "latency_ms", _non_negative_number(self.latency_ms, "latency_ms"))
        object.__setattr__(
            self,
            "estimated_tokens",
            _non_negative_int(self.estimated_tokens, "estimated_tokens"),
        )
        object.__setattr__(
            self,
            "estimated_cost_usd",
            _non_negative_number(self.estimated_cost_usd, "estimated_cost_usd"),
        )
        if self.actual_tokens is not None:
            object.__setattr__(
                self,
                "actual_tokens",
                _non_negative_int(self.actual_tokens, "actual_tokens"),
            )
        if self.actual_cost_usd is not None:
            object.__setattr__(
                self,
                "actual_cost_usd",
                _non_negative_number(self.actual_cost_usd, "actual_cost_usd"),
            )
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error must be a string or None")

    @property
    def usage_reported(self) -> bool:
        return self.actual_tokens is not None and self.actual_cost_usd is not None

    @property
    def key(self) -> EffectKey:
        return (self.scope, self.node_id, self.input_hash, self.effect_key)


@dataclass(frozen=True, slots=True)
class SideEffectAuditEntry:
    """One ``run_effect`` attempt, including replays and rollbacks."""

    scope: str
    node_id: str
    input_hash: str
    effect_key: str
    outcome: EffectOutcome
    recorded_at: datetime
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.scope, "scope")
        _nonempty(self.node_id, "node_id")
        _nonempty(self.input_hash, "input_hash")
        _nonempty(self.effect_key, "effect_key")
        outcome = (
            self.outcome if isinstance(self.outcome, EffectOutcome) else EffectOutcome(self.outcome)
        )
        object.__setattr__(self, "outcome", outcome)


class SideEffectLedger:
    """Registry of committed receipts and charged telemetry.

    With no ``storage``, the ledger stays in process memory. Pass a
    ``StorageBackend`` to persist receipts, audit rows, and effect telemetry
    in ``InMemoryStorage`` or PostgreSQL.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        storage: Any | None = None,
        poll_interval_s: float = 0.01,
    ) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._storage = storage
        self._poll_interval_s = poll_interval_s
        self._lock = threading.Lock()
        self._records: dict[EffectKey, SideEffectRecord] = {}
        self._waiters: dict[EffectKey, threading.Event] = {}
        self._audit: list[SideEffectAuditEntry] = []
        self._telemetry: list[TelemetryRecord] = []
        self._charged_tokens = 0
        self._charged_cost = 0.0
        self._charged_latency_ms = 0.0

    def now(self) -> datetime:
        return self._clock()

    def get(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> SideEffectRecord | None:
        """Return the stored record for this key, or ``None``."""

        key = self._key(scope, node_id, input_hash, effect_key)
        if self._storage is not None:
            record = self._storage.get_side_effect(*key)
            if record is None:
                return None
            return self._clone_record(record)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                return None
            return self._clone_record(record)

    def committed_receipt(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> Any:
        """Return a committed receipt, or raise ``KeyError`` if none exists."""

        record = self.get(scope, node_id, input_hash, effect_key)
        if record is None or record.status is not EffectStatus.COMMITTED:
            raise KeyError(effect_key)
        return _clone_receipt(record.receipt)

    def begin(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> SideEffectRecord | None:
        """Claim a key for execution, or return the committed record.

        If another caller is already running the same key, wait until that
        attempt commits or rolls back, then decide again.
        """

        key = self._key(scope, node_id, input_hash, effect_key)
        if self._storage is not None:
            return self._begin_stored(key)
        while True:
            waiter: threading.Event | None = None
            with self._lock:
                record = self._records.get(key)
                if record is not None and record.status is EffectStatus.COMMITTED:
                    return self._clone_record(record)
                if record is not None and record.status is EffectStatus.PENDING:
                    waiter = self._waiters.get(key)
                    if waiter is None:
                        waiter = threading.Event()
                        self._waiters[key] = waiter
                else:
                    started = self._clock()
                    pending = SideEffectRecord(
                        scope=scope,
                        node_id=node_id,
                        input_hash=input_hash,
                        effect_key=effect_key,
                        status=EffectStatus.PENDING,
                        started_at=started,
                    )
                    self._records[key] = pending
                    self._waiters[key] = threading.Event()
                    return None
            if waiter is not None:
                waiter.wait()

    def commit(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
        receipt: Any,
        *,
        tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
    ) -> SideEffectRecord:
        """Store a successful receipt and charge its telemetry once."""

        key = self._key(scope, node_id, input_hash, effect_key)
        tokens = _non_negative_int(tokens, "tokens")
        cost_usd = _non_negative_number(cost_usd, "cost_usd")
        latency_ms = _non_negative_number(latency_ms, "latency_ms")
        finished = self._clock()
        if self._storage is not None:
            return self._commit_stored(
                key,
                receipt,
                tokens=tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                finished=finished,
            )
        with self._lock:
            current = self._records.get(key)
            if current is not None and current.status is EffectStatus.COMMITTED:
                return self._clone_record(current)
            if current is None or current.status is not EffectStatus.PENDING:
                raise RuntimeError(f"effect {effect_key!r} is not pending")
            record = SideEffectRecord(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                status=EffectStatus.COMMITTED,
                receipt=_clone_receipt(receipt),
                tokens=tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                started_at=current.started_at,
                finished_at=finished,
                estimated_tokens=tokens,
                estimated_cost_usd=cost_usd,
            )
            self._records[key] = record
            self._charged_tokens += tokens
            self._charged_cost += cost_usd
            self._charged_latency_ms += latency_ms
            self._telemetry.append(
                TelemetryRecord(
                    scope=scope,
                    node_id=node_id,
                    input_hash=input_hash,
                    effect_key=effect_key,
                    tokens=tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    replayed=False,
                    recorded_at=finished,
                    execution_mode="LIVE",
                )
            )
            self._audit.append(
                SideEffectAuditEntry(
                    scope=scope,
                    node_id=node_id,
                    input_hash=input_hash,
                    effect_key=effect_key,
                    outcome=EffectOutcome.EXECUTED,
                    recorded_at=finished,
                    tokens=tokens,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                )
            )
            self._wake_locked(key)
            return self._clone_record(record)

    def rollback(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
        *,
        error: str | None = None,
    ) -> SideEffectRecord:
        """Drop a pending effect so a retry can execute it again."""

        key = self._key(scope, node_id, input_hash, effect_key)
        finished = self._clock()
        if self._storage is not None:
            return self._rollback_stored(key, error=error, finished=finished)
        with self._lock:
            current = self._records.get(key)
            if current is not None and current.status is EffectStatus.COMMITTED:
                raise RuntimeError(f"effect {effect_key!r} is already committed")
            record = SideEffectRecord(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                status=EffectStatus.FAILED,
                started_at=None if current is None else current.started_at,
                finished_at=finished,
                error=error,
            )
            self._records[key] = record
            self._audit.append(
                SideEffectAuditEntry(
                    scope=scope,
                    node_id=node_id,
                    input_hash=input_hash,
                    effect_key=effect_key,
                    outcome=EffectOutcome.ROLLED_BACK,
                    recorded_at=finished,
                    error=error,
                )
            )
            self._wake_locked(key)
            return self._clone_record(record)

    def note_replay(
        self,
        record: SideEffectRecord,
    ) -> None:
        """Audit a receipt reuse without charging telemetry again."""

        recorded_at = self._clock()
        audit = SideEffectAuditEntry(
            scope=record.scope,
            node_id=record.node_id,
            input_hash=record.input_hash,
            effect_key=record.effect_key,
            outcome=EffectOutcome.REPLAYED,
            recorded_at=recorded_at,
            tokens=record.tokens,
            cost_usd=record.cost_usd,
            latency_ms=record.latency_ms,
        )
        telemetry = TelemetryRecord(
            scope=record.scope,
            node_id=record.node_id,
            input_hash=record.input_hash,
            effect_key=record.effect_key,
            tokens=record.tokens,
            cost_usd=record.cost_usd,
            latency_ms=record.latency_ms,
            replayed=True,
            recorded_at=recorded_at,
            execution_mode="REPLAYED",
            historical_tokens=record.tokens,
            historical_cost_usd=record.cost_usd,
            historical_latency_ms=record.latency_ms,
        )
        if self._storage is not None:
            self._storage.append_side_effect_audit(audit)
            self._storage.append_side_effect_telemetry(telemetry)
            return
        with self._lock:
            self._audit.append(audit)
            self._telemetry.append(telemetry)

    def record_actual_usage(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
        *,
        tokens: int,
        cost_usd: float,
    ) -> SideEffectRecord:
        """Replace charged estimate with actual tokens and cost for a committed effect."""

        key = self._key(scope, node_id, input_hash, effect_key)
        tokens = _non_negative_int(tokens, "tokens")
        cost_usd = _non_negative_number(cost_usd, "cost_usd")
        if self._storage is not None:
            current = self._storage.get_side_effect(*key)
            if current is None or current.status is not EffectStatus.COMMITTED:
                raise RuntimeError(f"effect {effect_key!r} is not committed")
            record = self._with_actual_usage(current, tokens=tokens, cost_usd=cost_usd)
            self._storage.save_side_effect(record)
            return self._clone_record(record)
        with self._lock:
            current = self._records.get(key)
            if current is None or current.status is not EffectStatus.COMMITTED:
                raise RuntimeError(f"effect {effect_key!r} is not committed")
            record = self._with_actual_usage(current, tokens=tokens, cost_usd=cost_usd)
            self._charged_tokens += record.tokens - current.tokens
            self._charged_cost += record.cost_usd - current.cost_usd
            self._records[key] = record
            return self._clone_record(record)

    def audit_log(self) -> list[SideEffectAuditEntry]:
        """Return audit entries in the order they were recorded."""

        if self._storage is not None:
            return self._storage.list_side_effect_audit()
        with self._lock:
            return list(self._audit)

    def telemetry(self) -> list[TelemetryRecord]:
        """Return telemetry rows, including uncharged replay rows."""

        if self._storage is not None:
            return self._storage.list_side_effect_telemetry()
        with self._lock:
            return list(self._telemetry)

    def charged_tokens(self) -> int:
        return self._charged_totals()[0]

    def charged_cost_usd(self) -> float:
        return self._charged_totals()[1]

    def charged_latency_ms(self) -> float:
        return self._charged_totals()[2]

    def list_records(
        self,
        *,
        scope: str | None = None,
        node_id: str | None = None,
        input_hash: str | None = None,
    ) -> list[SideEffectRecord]:
        """Return stored records, optionally filtered, ordered by key."""

        if self._storage is not None:
            return [
                self._clone_record(record)
                for record in self._storage.list_side_effects(
                    scope=scope,
                    node_id=node_id,
                    input_hash=input_hash,
                )
            ]
        with self._lock:
            rows = [self._clone_record(record) for record in self._records.values()]
        if scope is not None:
            rows = [record for record in rows if record.scope == scope]
        if node_id is not None:
            rows = [record for record in rows if record.node_id == node_id]
        if input_hash is not None:
            rows = [record for record in rows if record.input_hash == input_hash]
        return sorted(rows, key=lambda record: record.key)

    def _begin_stored(self, key: EffectKey) -> SideEffectRecord | None:
        scope, node_id, input_hash, effect_key = key
        while True:
            current = self._storage.get_side_effect(*key)
            if current is not None and current.status is EffectStatus.COMMITTED:
                return self._clone_record(current)
            pending = SideEffectRecord(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                status=EffectStatus.PENDING,
                started_at=self._clock(),
            )
            if self._storage.try_begin_side_effect(pending):
                with self._lock:
                    self._waiters[key] = threading.Event()
                return None
            current = self._storage.get_side_effect(*key)
            if current is not None and current.status is EffectStatus.COMMITTED:
                return self._clone_record(current)
            waiter: threading.Event | None
            with self._lock:
                waiter = self._waiters.get(key)
            if waiter is not None:
                waiter.wait()
            else:
                time.sleep(self._poll_interval_s)

    def _commit_stored(
        self,
        key: EffectKey,
        receipt: Any,
        *,
        tokens: int,
        cost_usd: float,
        latency_ms: float,
        finished: datetime,
    ) -> SideEffectRecord:
        scope, node_id, input_hash, effect_key = key
        current = self._storage.get_side_effect(*key)
        if current is not None and current.status is EffectStatus.COMMITTED:
            self._storage.release_side_effect_claim(*key)
            self._wake(key)
            return self._clone_record(current)
        if current is None or current.status is not EffectStatus.PENDING:
            raise RuntimeError(f"effect {effect_key!r} is not pending")
        record = SideEffectRecord(
            scope=scope,
            node_id=node_id,
            input_hash=input_hash,
            effect_key=effect_key,
            status=EffectStatus.COMMITTED,
            receipt=_persistable_receipt(receipt),
            tokens=tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            started_at=current.started_at,
            finished_at=finished,
            estimated_tokens=tokens,
            estimated_cost_usd=cost_usd,
        )
        self._storage.save_side_effect(record)
        self._storage.append_side_effect_telemetry(
            TelemetryRecord(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                tokens=tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                replayed=False,
                recorded_at=finished,
                execution_mode="LIVE",
            )
        )
        self._storage.append_side_effect_audit(
            SideEffectAuditEntry(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                outcome=EffectOutcome.EXECUTED,
                recorded_at=finished,
                tokens=tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )
        )
        self._storage.release_side_effect_claim(*key)
        self._wake(key)
        return self._clone_record(record)

    def _rollback_stored(
        self,
        key: EffectKey,
        *,
        error: str | None,
        finished: datetime,
    ) -> SideEffectRecord:
        scope, node_id, input_hash, effect_key = key
        current = self._storage.get_side_effect(*key)
        if current is not None and current.status is EffectStatus.COMMITTED:
            raise RuntimeError(f"effect {effect_key!r} is already committed")
        record = SideEffectRecord(
            scope=scope,
            node_id=node_id,
            input_hash=input_hash,
            effect_key=effect_key,
            status=EffectStatus.FAILED,
            started_at=None if current is None else current.started_at,
            finished_at=finished,
            error=error,
        )
        self._storage.save_side_effect(record)
        self._storage.append_side_effect_audit(
            SideEffectAuditEntry(
                scope=scope,
                node_id=node_id,
                input_hash=input_hash,
                effect_key=effect_key,
                outcome=EffectOutcome.ROLLED_BACK,
                recorded_at=finished,
                error=error,
            )
        )
        self._storage.release_side_effect_claim(*key)
        self._wake(key)
        return self._clone_record(record)

    def _charged_totals(self) -> tuple[int, float, float]:
        if self._storage is not None:
            tokens = 0
            cost = 0.0
            latency = 0.0
            for record in self._storage.list_side_effects():
                if record.status is EffectStatus.COMMITTED:
                    tokens += record.tokens
                    cost += record.cost_usd
                    latency += record.latency_ms
            return tokens, cost, latency
        with self._lock:
            return self._charged_tokens, self._charged_cost, self._charged_latency_ms

    def _wake(self, key: EffectKey) -> None:
        with self._lock:
            self._wake_locked(key)

    def _wake_locked(self, key: EffectKey) -> None:
        waiter = self._waiters.pop(key, None)
        if waiter is not None:
            waiter.set()

    def _key(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> EffectKey:
        return (
            _nonempty(scope, "scope"),
            _nonempty(node_id, "node_id"),
            _nonempty(input_hash, "input_hash"),
            _nonempty(effect_key, "effect_key"),
        )

    def _clone_record(self, record: SideEffectRecord) -> SideEffectRecord:
        receipt = record.receipt
        if record.status is EffectStatus.COMMITTED:
            receipt = _clone_receipt(receipt)
        return SideEffectRecord(
            scope=record.scope,
            node_id=record.node_id,
            input_hash=record.input_hash,
            effect_key=record.effect_key,
            status=record.status,
            receipt=receipt,
            tokens=record.tokens,
            cost_usd=record.cost_usd,
            latency_ms=record.latency_ms,
            started_at=record.started_at,
            finished_at=record.finished_at,
            error=record.error,
            estimated_tokens=record.estimated_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
            actual_tokens=record.actual_tokens,
            actual_cost_usd=record.actual_cost_usd,
        )

    def _with_actual_usage(
        self,
        record: SideEffectRecord,
        *,
        tokens: int,
        cost_usd: float,
    ) -> SideEffectRecord:
        return SideEffectRecord(
            scope=record.scope,
            node_id=record.node_id,
            input_hash=record.input_hash,
            effect_key=record.effect_key,
            status=record.status,
            receipt=record.receipt,
            tokens=tokens,
            cost_usd=cost_usd,
            latency_ms=record.latency_ms,
            started_at=record.started_at,
            finished_at=record.finished_at,
            error=record.error,
            estimated_tokens=record.estimated_tokens,
            estimated_cost_usd=record.estimated_cost_usd,
            actual_tokens=tokens,
            actual_cost_usd=cost_usd,
        )


class SideEffectGuard:
    """Step handle that runs or replays keyed external operations."""

    def __init__(
        self,
        ledger: SideEffectLedger,
        *,
        scope: str,
        node_id: str,
        input_hash: str,
        mode: str,
    ) -> None:
        if not isinstance(ledger, SideEffectLedger):
            raise TypeError("ledger must be a SideEffectLedger")
        self._ledger = ledger
        self.scope = _nonempty(scope, "scope")
        self.node_id = _nonempty(node_id, "node_id")
        self.input_hash = _nonempty(input_hash, "input_hash")
        self.mode = _nonempty(mode, "mode")
        self._visit_tokens = 0
        self._visit_cost = 0.0
        self._visit_latency_ms = 0.0
        self._replayed: list[str] = []
        self._executed: list[str] = []
        self._reported: set[str] = set()
        self._charged_by_key: dict[str, tuple[int, float]] = {}

    @property
    def replayed_keys(self) -> tuple[str, ...]:
        return tuple(self._replayed)

    @property
    def executed_keys(self) -> tuple[str, ...]:
        return tuple(self._executed)

    @property
    def charged_tokens(self) -> int:
        """Tokens charged by effects that actually ran on this visit."""

        return self._visit_tokens

    @property
    def charged_cost_usd(self) -> float:
        return self._visit_cost

    @property
    def charged_latency_ms(self) -> float:
        return self._visit_latency_ms

    def was_replayed(self, effect_key: str) -> bool:
        return effect_key in self._replayed

    @property
    def reported_actuals(self) -> bool:
        return bool(self._reported)

    def report_usage(self, effect_key: str, *, tokens: int, cost_usd: float) -> None:
        """Record actual tokens and cost after ``run_effect`` returns.

        ``run_effect`` stores the caller's estimate and the measured latency.
        Call this once the provider response is known. Replay visits must not
        report usage again.
        """

        _nonempty(effect_key, "effect_key")
        if effect_key in self._replayed:
            raise RuntimeError(f"effect {effect_key!r} was replayed and cannot report new usage")
        if effect_key not in self._executed:
            raise RuntimeError(f"effect {effect_key!r} has not executed on this visit")
        record = self._ledger.record_actual_usage(
            self.scope,
            self.node_id,
            self.input_hash,
            effect_key,
            tokens=tokens,
            cost_usd=cost_usd,
        )
        previous_tokens, previous_cost = self._charged_by_key.get(effect_key, (0, 0.0))
        self._visit_tokens += record.tokens - previous_tokens
        self._visit_cost += record.cost_usd - previous_cost
        self._charged_by_key[effect_key] = (record.tokens, record.cost_usd)
        self._reported.add(effect_key)

    def run_effect(
        self,
        effect_key: str,
        fn: Callable[[], T],
        *,
        tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> T:
        """Run ``fn`` once for this key, or return the committed receipt.

        A committed receipt is returned for retries and for re-execution in
        ``REPLAY_EXACT`` or ``PARTIAL_REEXEC``. A new key executes ``fn`` and
        writes an audit entry. If ``fn`` raises, the attempt is rolled back
        and the exception is propagated.
        """

        _nonempty(effect_key, "effect_key")
        if not callable(fn):
            raise TypeError("fn must be callable")
        tokens = _non_negative_int(tokens, "tokens")
        cost_usd = _non_negative_number(cost_usd, "cost_usd")

        committed = self._ledger.begin(
            self.scope,
            self.node_id,
            self.input_hash,
            effect_key,
        )
        if committed is not None:
            self._ledger.note_replay(committed)
            self._replayed.append(effect_key)
            return _clone_receipt(committed.receipt)

        started = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:
            self._ledger.rollback(
                self.scope,
                self.node_id,
                self.input_hash,
                effect_key,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = self._ledger.commit(
            self.scope,
            self.node_id,
            self.input_hash,
            effect_key,
            result,
            tokens=tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
        self._executed.append(effect_key)
        self._visit_tokens += tokens
        self._visit_cost += cost_usd
        self._visit_latency_ms += latency_ms
        self._charged_by_key[effect_key] = (tokens, cost_usd)
        return _clone_receipt(record.receipt)
