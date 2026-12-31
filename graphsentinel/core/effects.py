"""Replay-safe side-effect registry and telemetry accounting.

External operations are keyed by ``(scope, node_id, input_hash, effect_key)``.
``scope`` is the engine ``replay_scope``, which defaults to ``run_id``. A
committed effect returns its stored receipt instead of running again, so a
retry, a ``PARTIAL_REEXEC`` visit, or a replay that still calls the node does
not repeat an API call, a DB/S3 write, or a tool invocation.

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
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("error must be a string or None")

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
    """In-memory registry of committed receipts and charged telemetry."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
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
        with self._lock:
            self._audit.append(
                SideEffectAuditEntry(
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
            )
            self._telemetry.append(
                TelemetryRecord(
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
            )

    def audit_log(self) -> list[SideEffectAuditEntry]:
        """Return audit entries in the order they were recorded."""

        with self._lock:
            return list(self._audit)

    def telemetry(self) -> list[TelemetryRecord]:
        """Return telemetry rows, including uncharged replay rows."""

        with self._lock:
            return list(self._telemetry)

    def charged_tokens(self) -> int:
        with self._lock:
            return self._charged_tokens

    def charged_cost_usd(self) -> float:
        with self._lock:
            return self._charged_cost

    def charged_latency_ms(self) -> float:
        with self._lock:
            return self._charged_latency_ms

    def list_records(
        self,
        *,
        scope: str | None = None,
        node_id: str | None = None,
        input_hash: str | None = None,
    ) -> list[SideEffectRecord]:
        """Return stored records, optionally filtered, ordered by key."""

        with self._lock:
            rows = [self._clone_record(record) for record in self._records.values()]
        if scope is not None:
            rows = [record for record in rows if record.scope == scope]
        if node_id is not None:
            rows = [record for record in rows if record.node_id == node_id]
        if input_hash is not None:
            rows = [record for record in rows if record.input_hash == input_hash]
        return sorted(rows, key=lambda record: record.key)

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
        return _clone_receipt(record.receipt)
