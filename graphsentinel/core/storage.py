"""Storage protocol plus in-memory and PostgreSQL backends.

Artifacts are global and keyed only by ``input_hash``, so an unchanged slice
can be replayed in a later run. Node execution rows are scoped to a run and
remember the hash and upstream ids used for that visit. Side-effect receipts
are keyed by ``(scope, node_id, input_hash, effect_key)`` so a retry or a
later process can reuse a committed external call. Both backends normalize
JSON payloads through the canonical encoder, so a value read back from
memory matches the value read back from PostgreSQL.

``PostgresStorage`` commits the dedicated connection after each call. Install
the driver with ``pip install 'graphsentinel[postgres]'``.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Protocol, runtime_checkable

from graphsentinel.core.effects import (
    EffectOutcome,
    EffectStatus,
    SideEffectAuditEntry,
    SideEffectRecord,
)
from graphsentinel.core.hashing import canonical_json, from_jsonable, to_jsonable
from graphsentinel.core.models import (
    MemoizedArtifact,
    NodeExecutionRecord,
    NodeStatus,
    RunRecord,
    TelemetryRecord,
)


class StorageError(Exception):
    """Base error for storage failures that are not driver-specific."""


class RunNotFoundError(StorageError):
    """Raised when a node execution is read or written for an unknown run."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"unknown run_id: {run_id}")
        self.run_id = run_id


@runtime_checkable
class StorageBackend(Protocol):
    """Persistence for runs, node executions, and hash-addressed artifacts."""

    def save_run(self, record: RunRecord) -> None:
        """Insert or replace a run."""

    def get_run(self, run_id: str) -> RunRecord | None:
        """Return a run, or ``None`` when it does not exist."""

    def save_node_execution(self, record: NodeExecutionRecord) -> None:
        """Insert or replace the execution row for ``(run_id, node_id)``."""

    def get_node_execution(self, run_id: str, node_id: str) -> NodeExecutionRecord | None:
        """Return one node's execution, or ``None`` if it has not run."""

    def list_node_executions(self, run_id: str) -> list[NodeExecutionRecord]:
        """Return a run's execution rows ordered by ``node_id``."""

    def save_artifact(self, artifact: MemoizedArtifact) -> None:
        """Insert or replace the artifact stored at ``input_hash``."""

    def get_artifact(self, input_hash: str) -> MemoizedArtifact | None:
        """Return the artifact for ``input_hash``, or ``None``."""

    def delete_artifact(self, input_hash: str) -> None:
        """Drop a memoized artifact. Missing keys are a no-op."""

    def get_side_effect(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> SideEffectRecord | None:
        """Return one side-effect row, or ``None``."""

    def save_side_effect(self, record: SideEffectRecord) -> None:
        """Insert or replace a side-effect row."""

    def try_begin_side_effect(self, record: SideEffectRecord) -> bool:
        """Claim a key as ``pending``. Return ``True`` when this caller owns it."""

    def release_side_effect_claim(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> None:
        """Release any process claim held for this key."""

    def list_side_effects(
        self,
        *,
        scope: str | None = None,
        node_id: str | None = None,
        input_hash: str | None = None,
    ) -> list[SideEffectRecord]:
        """Return stored side-effect rows, optionally filtered."""

    def append_side_effect_audit(self, entry: SideEffectAuditEntry) -> None:
        """Append one audit row."""

    def list_side_effect_audit(self) -> list[SideEffectAuditEntry]:
        """Return audit rows in insertion order."""

    def append_side_effect_telemetry(self, record: TelemetryRecord) -> None:
        """Append one effect telemetry row."""

    def list_side_effect_telemetry(self) -> list[TelemetryRecord]:
        """Return effect telemetry rows in insertion order."""


def _load_json(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _dump_payload(value: Any) -> str:
    """Encode an arbitrary JSON payload as a one-element array.

    A bare JSON string is ambiguous once a driver may return either raw JSON
    text or an already-decoded value. The array envelope keeps both paths
    identical, including when the memoized output itself is a string.
    """

    return canonical_json([value])


def _load_payload(value: Any) -> Any:
    loaded = _load_json(value)
    if not isinstance(loaded, list) or len(loaded) != 1:
        raise StorageError("artifact payload envelope is invalid")
    return from_jsonable(loaded[0])


def _as_datetime(value: Any, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise StorageError(f"{field_name} must be a datetime, got {type(value).__name__}")
    return value


def _as_optional_datetime(value: Any, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _as_datetime(value, field_name)


def _persist_run(record: RunRecord) -> RunRecord:
    return RunRecord(
        run_id=record.run_id,
        graph_id=record.graph_id,
        created_at=record.created_at,
        metadata=to_jsonable(dict(record.metadata)),
    )


def _restore_run(record: RunRecord) -> RunRecord:
    return RunRecord(
        run_id=record.run_id,
        graph_id=record.graph_id,
        created_at=record.created_at,
        metadata=from_jsonable(record.metadata),
    )


def _clone_execution(record: NodeExecutionRecord) -> NodeExecutionRecord:
    return NodeExecutionRecord(
        run_id=record.run_id,
        node_id=record.node_id,
        input_hash=record.input_hash,
        status=record.status,
        upstream_ids=record.upstream_ids,
        output_hash=record.output_hash,
        started_at=record.started_at,
        finished_at=record.finished_at,
        tokens=record.tokens,
        cost_usd=record.cost_usd,
        latency_ms=record.latency_ms,
    )


def _persist_artifact(artifact: MemoizedArtifact) -> MemoizedArtifact:
    return MemoizedArtifact(
        input_hash=artifact.input_hash,
        node_id=artifact.node_id,
        config_version=artifact.config_version,
        payload=to_jsonable(artifact.payload),
        created_at=artifact.created_at,
    )


def _restore_artifact(artifact: MemoizedArtifact) -> MemoizedArtifact:
    return MemoizedArtifact(
        input_hash=artifact.input_hash,
        node_id=artifact.node_id,
        config_version=artifact.config_version,
        payload=from_jsonable(artifact.payload),
        created_at=artifact.created_at,
    )


def _clone_effect(record: SideEffectRecord) -> SideEffectRecord:
    receipt = record.receipt
    if record.status is EffectStatus.COMMITTED and receipt is not None:
        receipt = from_jsonable(to_jsonable(receipt))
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


def _clone_audit(entry: SideEffectAuditEntry) -> SideEffectAuditEntry:
    return SideEffectAuditEntry(
        scope=entry.scope,
        node_id=entry.node_id,
        input_hash=entry.input_hash,
        effect_key=entry.effect_key,
        outcome=entry.outcome,
        recorded_at=entry.recorded_at,
        tokens=entry.tokens,
        cost_usd=entry.cost_usd,
        latency_ms=entry.latency_ms,
        error=entry.error,
    )


def _clone_effect_telemetry(record: TelemetryRecord) -> TelemetryRecord:
    return TelemetryRecord(
        scope=record.scope,
        node_id=record.node_id,
        input_hash=record.input_hash,
        tokens=record.tokens,
        cost_usd=record.cost_usd,
        latency_ms=record.latency_ms,
        replayed=record.replayed,
        recorded_at=record.recorded_at,
        effect_key=record.effect_key,
        execution_mode=record.execution_mode,
        run_id=record.run_id,
        historical_tokens=record.historical_tokens,
        historical_cost_usd=record.historical_cost_usd,
        historical_latency_ms=record.historical_latency_ms,
    )


def _advisory_keys(scope: str, node_id: str, input_hash: str, effect_key: str) -> tuple[int, int]:
    digest = hashlib.sha256(
        "\0".join((scope, node_id, input_hash, effect_key)).encode("utf-8")
    ).digest()
    return (
        int.from_bytes(digest[:4], "big", signed=True),
        int.from_bytes(digest[4:8], "big", signed=True),
    )


def _effect_matches(
    record: SideEffectRecord,
    *,
    scope: str | None,
    node_id: str | None,
    input_hash: str | None,
) -> bool:
    if scope is not None and record.scope != scope:
        return False
    if node_id is not None and record.node_id != node_id:
        return False
    if input_hash is not None and record.input_hash != input_hash:
        return False
    return True


class InMemoryStorage:
    """Process-local backend. Reads return copies with mapping keys restored."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, RunRecord] = {}
        self._executions: dict[tuple[str, str], NodeExecutionRecord] = {}
        self._artifacts: dict[str, MemoizedArtifact] = {}
        self._effects: dict[tuple[str, str, str, str], SideEffectRecord] = {}
        self._effect_audit: list[SideEffectAuditEntry] = []
        self._effect_telemetry: list[TelemetryRecord] = []

    def save_run(self, record: RunRecord) -> None:
        stored = _persist_run(record)
        with self._lock:
            self._runs[stored.run_id] = stored

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            record = self._runs.get(run_id)
            if record is None:
                return None
            return _restore_run(record)

    def save_node_execution(self, record: NodeExecutionRecord) -> None:
        stored = _clone_execution(record)
        with self._lock:
            if stored.run_id not in self._runs:
                raise RunNotFoundError(stored.run_id)
            self._executions[(stored.run_id, stored.node_id)] = stored

    def get_node_execution(self, run_id: str, node_id: str) -> NodeExecutionRecord | None:
        with self._lock:
            if run_id not in self._runs:
                raise RunNotFoundError(run_id)
            record = self._executions.get((run_id, node_id))
            if record is None:
                return None
            return _clone_execution(record)

    def list_node_executions(self, run_id: str) -> list[NodeExecutionRecord]:
        with self._lock:
            if run_id not in self._runs:
                raise RunNotFoundError(run_id)
            rows = [
                _clone_execution(record)
                for (stored_run, _), record in self._executions.items()
                if stored_run == run_id
            ]
        return sorted(rows, key=lambda record: record.node_id)

    def save_artifact(self, artifact: MemoizedArtifact) -> None:
        stored = _persist_artifact(artifact)
        with self._lock:
            self._artifacts[stored.input_hash] = stored

    def get_artifact(self, input_hash: str) -> MemoizedArtifact | None:
        with self._lock:
            artifact = self._artifacts.get(input_hash)
            if artifact is None:
                return None
            return _restore_artifact(artifact)

    def delete_artifact(self, input_hash: str) -> None:
        with self._lock:
            self._artifacts.pop(input_hash, None)

    def get_side_effect(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> SideEffectRecord | None:
        with self._lock:
            record = self._effects.get((scope, node_id, input_hash, effect_key))
            if record is None:
                return None
            return _clone_effect(record)

    def save_side_effect(self, record: SideEffectRecord) -> None:
        stored = _clone_effect(record)
        with self._lock:
            self._effects[stored.key] = stored

    def try_begin_side_effect(self, record: SideEffectRecord) -> bool:
        stored = _clone_effect(record)
        if stored.status is not EffectStatus.PENDING:
            raise ValueError("try_begin_side_effect requires a pending record")
        with self._lock:
            current = self._effects.get(stored.key)
            if current is not None and current.status in (
                EffectStatus.PENDING,
                EffectStatus.COMMITTED,
            ):
                return False
            self._effects[stored.key] = stored
            return True

    def release_side_effect_claim(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> None:
        return None

    def list_side_effects(
        self,
        *,
        scope: str | None = None,
        node_id: str | None = None,
        input_hash: str | None = None,
    ) -> list[SideEffectRecord]:
        with self._lock:
            rows = [
                _clone_effect(record)
                for record in self._effects.values()
                if _effect_matches(record, scope=scope, node_id=node_id, input_hash=input_hash)
            ]
        return sorted(rows, key=lambda record: record.key)

    def append_side_effect_audit(self, entry: SideEffectAuditEntry) -> None:
        stored = _clone_audit(entry)
        with self._lock:
            self._effect_audit.append(stored)

    def list_side_effect_audit(self) -> list[SideEffectAuditEntry]:
        with self._lock:
            return [_clone_audit(entry) for entry in self._effect_audit]

    def append_side_effect_telemetry(self, record: TelemetryRecord) -> None:
        stored = _clone_effect_telemetry(record)
        with self._lock:
            self._effect_telemetry.append(stored)

    def list_side_effect_telemetry(self) -> list[TelemetryRecord]:
        with self._lock:
            return [_clone_effect_telemetry(record) for record in self._effect_telemetry]


class _Cursor(Protocol):
    def execute(self, query: str, params: Sequence[Any] | None = None) -> Any:
        """Run one statement."""

    def fetchone(self) -> Sequence[Any] | None:
        """Return the next row, or ``None``."""

    def fetchall(self) -> Sequence[Sequence[Any]]:
        """Return the remaining rows."""

    def __enter__(self) -> "_Cursor":
        """Enter the cursor context."""

    def __exit__(self, *args: object) -> None:
        """Leave the cursor context."""


class _Connection(Protocol):
    def cursor(self) -> _Cursor:
        """Open a cursor."""

    def commit(self) -> None:
        """Commit the current transaction."""

    def rollback(self) -> None:
        """Roll back the current transaction."""

    def close(self) -> None:
        """Close the connection."""


_CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS graphsentinel_runs (
    run_id TEXT PRIMARY KEY,
    graph_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    metadata JSONB NOT NULL
)
"""

_CREATE_EXECUTIONS = """
CREATE TABLE IF NOT EXISTS graphsentinel_node_executions (
    run_id TEXT NOT NULL REFERENCES graphsentinel_runs (run_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    upstream_ids JSONB NOT NULL,
    output_hash TEXT,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, node_id)
)
"""

_ALTER_EXECUTION_USAGE = (
    "ALTER TABLE graphsentinel_node_executions ADD COLUMN IF NOT EXISTS tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE graphsentinel_node_executions ADD COLUMN IF NOT EXISTS cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0",
    "ALTER TABLE graphsentinel_node_executions ADD COLUMN IF NOT EXISTS latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0",
)

_CREATE_EXECUTION_INDEX = """
CREATE INDEX IF NOT EXISTS graphsentinel_node_executions_by_input_hash
    ON graphsentinel_node_executions (input_hash)
"""

_CREATE_ARTIFACTS = """
CREATE TABLE IF NOT EXISTS graphsentinel_artifacts (
    input_hash TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    config_version TEXT NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
)
"""

_UPSERT_RUN = """
INSERT INTO graphsentinel_runs (run_id, graph_id, created_at, metadata)
VALUES (%s, %s, %s, %s::jsonb)
ON CONFLICT (run_id) DO UPDATE SET
    graph_id = EXCLUDED.graph_id,
    created_at = EXCLUDED.created_at,
    metadata = EXCLUDED.metadata
"""

_UPSERT_EXECUTION = """
INSERT INTO graphsentinel_node_executions (
    run_id, node_id, input_hash, status, upstream_ids, output_hash, started_at, finished_at,
    tokens, cost_usd, latency_ms
) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
ON CONFLICT (run_id, node_id) DO UPDATE SET
    input_hash = EXCLUDED.input_hash,
    status = EXCLUDED.status,
    upstream_ids = EXCLUDED.upstream_ids,
    output_hash = EXCLUDED.output_hash,
    started_at = EXCLUDED.started_at,
    finished_at = EXCLUDED.finished_at,
    tokens = EXCLUDED.tokens,
    cost_usd = EXCLUDED.cost_usd,
    latency_ms = EXCLUDED.latency_ms
"""

_UPSERT_ARTIFACT = """
INSERT INTO graphsentinel_artifacts (
    input_hash, node_id, config_version, payload, created_at
) VALUES (%s, %s, %s, %s::jsonb, %s)
ON CONFLICT (input_hash) DO UPDATE SET
    node_id = EXCLUDED.node_id,
    config_version = EXCLUDED.config_version,
    payload = EXCLUDED.payload,
    created_at = EXCLUDED.created_at
"""

_SELECT_RUN = """
SELECT run_id, graph_id, created_at, metadata
FROM graphsentinel_runs
WHERE run_id = %s
"""

_SELECT_RUN_EXISTS = """
SELECT 1 FROM graphsentinel_runs WHERE run_id = %s
"""

_SELECT_EXECUTION = """
SELECT run_id, node_id, input_hash, status, upstream_ids, output_hash, started_at, finished_at,
    tokens, cost_usd, latency_ms
FROM graphsentinel_node_executions
WHERE run_id = %s AND node_id = %s
"""

_SELECT_EXECUTIONS = """
SELECT run_id, node_id, input_hash, status, upstream_ids, output_hash, started_at, finished_at,
    tokens, cost_usd, latency_ms
FROM graphsentinel_node_executions
WHERE run_id = %s
ORDER BY node_id
"""

_SELECT_ARTIFACT = """
SELECT input_hash, node_id, config_version, payload, created_at
FROM graphsentinel_artifacts
WHERE input_hash = %s
"""

_DELETE_ARTIFACT = """
DELETE FROM graphsentinel_artifacts WHERE input_hash = %s
"""

_CREATE_SIDE_EFFECTS = """
CREATE TABLE IF NOT EXISTS graphsentinel_side_effects (
    scope TEXT NOT NULL,
    node_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    effect_key TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt JSONB,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    error TEXT,
    estimated_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    actual_tokens INTEGER,
    actual_cost_usd DOUBLE PRECISION,
    PRIMARY KEY (scope, node_id, input_hash, effect_key)
)
"""

_ALTER_SIDE_EFFECT_USAGE = (
    "ALTER TABLE graphsentinel_side_effects ADD COLUMN IF NOT EXISTS estimated_tokens INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE graphsentinel_side_effects ADD COLUMN IF NOT EXISTS estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0",
    "ALTER TABLE graphsentinel_side_effects ADD COLUMN IF NOT EXISTS actual_tokens INTEGER",
    "ALTER TABLE graphsentinel_side_effects ADD COLUMN IF NOT EXISTS actual_cost_usd DOUBLE PRECISION",
)

_CREATE_SIDE_EFFECT_AUDIT = """
CREATE TABLE IF NOT EXISTS graphsentinel_side_effect_audit (
    id BIGSERIAL PRIMARY KEY,
    scope TEXT NOT NULL,
    node_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    effect_key TEXT NOT NULL,
    outcome TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    error TEXT
)
"""

_CREATE_SIDE_EFFECT_TELEMETRY = """
CREATE TABLE IF NOT EXISTS graphsentinel_side_effect_telemetry (
    id BIGSERIAL PRIMARY KEY,
    scope TEXT NOT NULL,
    node_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    effect_key TEXT,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    replayed BOOLEAN NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    execution_mode TEXT NOT NULL,
    run_id TEXT,
    historical_tokens INTEGER NOT NULL DEFAULT 0,
    historical_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    historical_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0
)
"""

_UPSERT_SIDE_EFFECT = """
INSERT INTO graphsentinel_side_effects (
    scope, node_id, input_hash, effect_key, status, receipt, tokens, cost_usd,
    latency_ms, started_at, finished_at, error, estimated_tokens, estimated_cost_usd,
    actual_tokens, actual_cost_usd
) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (scope, node_id, input_hash, effect_key) DO UPDATE SET
    status = EXCLUDED.status,
    receipt = EXCLUDED.receipt,
    tokens = EXCLUDED.tokens,
    cost_usd = EXCLUDED.cost_usd,
    latency_ms = EXCLUDED.latency_ms,
    started_at = EXCLUDED.started_at,
    finished_at = EXCLUDED.finished_at,
    error = EXCLUDED.error,
    estimated_tokens = EXCLUDED.estimated_tokens,
    estimated_cost_usd = EXCLUDED.estimated_cost_usd,
    actual_tokens = EXCLUDED.actual_tokens,
    actual_cost_usd = EXCLUDED.actual_cost_usd
"""

_SELECT_SIDE_EFFECT = """
SELECT scope, node_id, input_hash, effect_key, status, receipt, tokens, cost_usd,
    latency_ms, started_at, finished_at, error, estimated_tokens, estimated_cost_usd,
    actual_tokens, actual_cost_usd
FROM graphsentinel_side_effects
WHERE scope = %s AND node_id = %s AND input_hash = %s AND effect_key = %s
"""

_SELECT_SIDE_EFFECTS = """
SELECT scope, node_id, input_hash, effect_key, status, receipt, tokens, cost_usd,
    latency_ms, started_at, finished_at, error, estimated_tokens, estimated_cost_usd,
    actual_tokens, actual_cost_usd
FROM graphsentinel_side_effects
ORDER BY scope, node_id, input_hash, effect_key
"""

_INSERT_SIDE_EFFECT_AUDIT = """
INSERT INTO graphsentinel_side_effect_audit (
    scope, node_id, input_hash, effect_key, outcome, recorded_at, tokens, cost_usd,
    latency_ms, error
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_SELECT_SIDE_EFFECT_AUDIT = """
SELECT scope, node_id, input_hash, effect_key, outcome, recorded_at, tokens, cost_usd,
    latency_ms, error
FROM graphsentinel_side_effect_audit
ORDER BY id
"""

_INSERT_SIDE_EFFECT_TELEMETRY = """
INSERT INTO graphsentinel_side_effect_telemetry (
    scope, node_id, input_hash, effect_key, tokens, cost_usd, latency_ms, replayed,
    recorded_at, execution_mode, run_id, historical_tokens, historical_cost_usd,
    historical_latency_ms
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_SELECT_SIDE_EFFECT_TELEMETRY = """
SELECT scope, node_id, input_hash, effect_key, tokens, cost_usd, latency_ms, replayed,
    recorded_at, execution_mode, run_id, historical_tokens, historical_cost_usd,
    historical_latency_ms
FROM graphsentinel_side_effect_telemetry
ORDER BY id
"""

_TRY_ADVISORY_LOCK = "SELECT pg_try_advisory_lock(%s, %s)"
_ADVISORY_UNLOCK = "SELECT pg_advisory_unlock(%s, %s)"


def _is_foreign_key_violation(exc: Exception) -> bool:
    sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    return sqlstate == "23503"


class PostgresStorage:
    """PostgreSQL backend. ``connection`` is a psycopg-style connection.

    Each public method runs in one transaction and commits on success.
    Pass a dedicated connection. Cursors must return tuples in column
    order. Artifact payloads are stored as a one-element JSON array so a
    string output round-trips whether the driver returns raw JSON or
    decoded values. The artifact key is still ``input_hash``.
    """

    def __init__(self, connection: _Connection) -> None:
        self._conn = connection
        self._claim_lock = threading.Lock()
        self._held_effect_locks: dict[tuple[str, str, str, str], tuple[int, int]] = {}

    @classmethod
    def connect(cls, dsn: str) -> PostgresStorage:
        """Open a psycopg connection, create tables, and return the backend."""

        try:
            import psycopg
        except ImportError as exc:
            raise ImportError(
                "PostgreSQL support requires psycopg. "
                "Install it with: pip install 'graphsentinel[postgres]'"
            ) from exc
        connection = psycopg.connect(dsn)
        storage = cls(connection)
        storage.ensure_schema()
        return storage

    def close(self) -> None:
        """Close the underlying connection."""

        self._conn.close()

    def __enter__(self) -> PostgresStorage:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[_Cursor]:
        with self._conn.cursor() as cursor:
            try:
                yield cursor
            except Exception:
                self._conn.rollback()
                raise
            else:
                try:
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise

    def ensure_schema(self) -> None:
        """Create tables and indexes if they are not already present."""

        with self._transaction() as cursor:
            cursor.execute(_CREATE_RUNS)
            cursor.execute(_CREATE_EXECUTIONS)
            for statement in _ALTER_EXECUTION_USAGE:
                cursor.execute(statement)
            cursor.execute(_CREATE_EXECUTION_INDEX)
            cursor.execute(_CREATE_ARTIFACTS)
            cursor.execute(_CREATE_SIDE_EFFECTS)
            for statement in _ALTER_SIDE_EFFECT_USAGE:
                cursor.execute(statement)
            cursor.execute(_CREATE_SIDE_EFFECT_AUDIT)
            cursor.execute(_CREATE_SIDE_EFFECT_TELEMETRY)

    def save_run(self, record: RunRecord) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                _UPSERT_RUN,
                (
                    record.run_id,
                    record.graph_id,
                    record.created_at,
                    canonical_json(dict(record.metadata)),
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_RUN, (run_id,))
            row = cursor.fetchone()
        if row is None:
            return None
        return _run_from_row(row)

    def save_node_execution(self, record: NodeExecutionRecord) -> None:
        stored = _clone_execution(record)
        try:
            with self._transaction() as cursor:
                cursor.execute(_SELECT_RUN_EXISTS, (stored.run_id,))
                if cursor.fetchone() is None:
                    raise RunNotFoundError(stored.run_id)
                cursor.execute(
                    _UPSERT_EXECUTION,
                    (
                        stored.run_id,
                        stored.node_id,
                        stored.input_hash,
                        stored.status.value,
                        canonical_json(list(stored.upstream_ids)),
                        stored.output_hash,
                        stored.started_at,
                        stored.finished_at,
                        stored.tokens,
                        stored.cost_usd,
                        stored.latency_ms,
                    ),
                )
        except RunNotFoundError:
            raise
        except Exception as exc:
            if _is_foreign_key_violation(exc):
                raise RunNotFoundError(stored.run_id) from exc
            raise

    def get_node_execution(self, run_id: str, node_id: str) -> NodeExecutionRecord | None:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_RUN_EXISTS, (run_id,))
            if cursor.fetchone() is None:
                raise RunNotFoundError(run_id)
            cursor.execute(_SELECT_EXECUTION, (run_id, node_id))
            row = cursor.fetchone()
        if row is None:
            return None
        return _execution_from_row(row)

    def list_node_executions(self, run_id: str) -> list[NodeExecutionRecord]:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_RUN_EXISTS, (run_id,))
            if cursor.fetchone() is None:
                raise RunNotFoundError(run_id)
            cursor.execute(_SELECT_EXECUTIONS, (run_id,))
            rows = cursor.fetchall()
        return [_execution_from_row(row) for row in rows]

    def save_artifact(self, artifact: MemoizedArtifact) -> None:
        with self._transaction() as cursor:
            cursor.execute(
                _UPSERT_ARTIFACT,
                (
                    artifact.input_hash,
                    artifact.node_id,
                    artifact.config_version,
                    _dump_payload(artifact.payload),
                    artifact.created_at,
                ),
            )

    def get_artifact(self, input_hash: str) -> MemoizedArtifact | None:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_ARTIFACT, (input_hash,))
            row = cursor.fetchone()
        if row is None:
            return None
        return _artifact_from_row(row)

    def delete_artifact(self, input_hash: str) -> None:
        with self._transaction() as cursor:
            cursor.execute(_DELETE_ARTIFACT, (input_hash,))

    def get_side_effect(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> SideEffectRecord | None:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_SIDE_EFFECT, (scope, node_id, input_hash, effect_key))
            row = cursor.fetchone()
        if row is None:
            return None
        return _effect_from_row(row)

    def save_side_effect(self, record: SideEffectRecord) -> None:
        stored = _clone_effect(record)
        receipt = None if stored.receipt is None else _dump_payload(stored.receipt)
        with self._transaction() as cursor:
            cursor.execute(
                _UPSERT_SIDE_EFFECT,
                (
                    stored.scope,
                    stored.node_id,
                    stored.input_hash,
                    stored.effect_key,
                    stored.status.value,
                    receipt,
                    stored.tokens,
                    stored.cost_usd,
                    stored.latency_ms,
                    stored.started_at,
                    stored.finished_at,
                    stored.error,
                    stored.estimated_tokens,
                    stored.estimated_cost_usd,
                    stored.actual_tokens,
                    stored.actual_cost_usd,
                ),
            )

    def try_begin_side_effect(self, record: SideEffectRecord) -> bool:
        stored = _clone_effect(record)
        if stored.status is not EffectStatus.PENDING:
            raise ValueError("try_begin_side_effect requires a pending record")
        lock_ids = _advisory_keys(stored.scope, stored.node_id, stored.input_hash, stored.effect_key)
        with self._claim_lock:
            if stored.key in self._held_effect_locks:
                return False
            with self._transaction() as cursor:
                cursor.execute(_TRY_ADVISORY_LOCK, lock_ids)
                locked = cursor.fetchone()
                if not locked or not locked[0]:
                    return False
                cursor.execute(
                    _SELECT_SIDE_EFFECT,
                    (stored.scope, stored.node_id, stored.input_hash, stored.effect_key),
                )
                row = cursor.fetchone()
                current = None if row is None else _effect_from_row(row)
                if current is not None and current.status is EffectStatus.COMMITTED:
                    cursor.execute(_ADVISORY_UNLOCK, lock_ids)
                    return False
                receipt = None if stored.receipt is None else _dump_payload(stored.receipt)
                cursor.execute(
                    _UPSERT_SIDE_EFFECT,
                    (
                        stored.scope,
                        stored.node_id,
                        stored.input_hash,
                        stored.effect_key,
                        stored.status.value,
                        receipt,
                        stored.tokens,
                        stored.cost_usd,
                        stored.latency_ms,
                        stored.started_at,
                        stored.finished_at,
                        stored.error,
                        stored.estimated_tokens,
                        stored.estimated_cost_usd,
                        stored.actual_tokens,
                        stored.actual_cost_usd,
                    ),
                )
            self._held_effect_locks[stored.key] = lock_ids
            return True

    def release_side_effect_claim(
        self,
        scope: str,
        node_id: str,
        input_hash: str,
        effect_key: str,
    ) -> None:
        key = (scope, node_id, input_hash, effect_key)
        with self._claim_lock:
            lock_ids = self._held_effect_locks.pop(key, None)
            if lock_ids is None:
                return
            with self._transaction() as cursor:
                cursor.execute(_ADVISORY_UNLOCK, lock_ids)

    def list_side_effects(
        self,
        *,
        scope: str | None = None,
        node_id: str | None = None,
        input_hash: str | None = None,
    ) -> list[SideEffectRecord]:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_SIDE_EFFECTS)
            rows = cursor.fetchall()
        records = [_effect_from_row(row) for row in rows]
        return [
            record
            for record in records
            if _effect_matches(record, scope=scope, node_id=node_id, input_hash=input_hash)
        ]

    def append_side_effect_audit(self, entry: SideEffectAuditEntry) -> None:
        stored = _clone_audit(entry)
        with self._transaction() as cursor:
            cursor.execute(
                _INSERT_SIDE_EFFECT_AUDIT,
                (
                    stored.scope,
                    stored.node_id,
                    stored.input_hash,
                    stored.effect_key,
                    stored.outcome.value,
                    stored.recorded_at,
                    stored.tokens,
                    stored.cost_usd,
                    stored.latency_ms,
                    stored.error,
                ),
            )

    def list_side_effect_audit(self) -> list[SideEffectAuditEntry]:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_SIDE_EFFECT_AUDIT)
            rows = cursor.fetchall()
        return [_audit_from_row(row) for row in rows]

    def append_side_effect_telemetry(self, record: TelemetryRecord) -> None:
        stored = _clone_effect_telemetry(record)
        with self._transaction() as cursor:
            cursor.execute(
                _INSERT_SIDE_EFFECT_TELEMETRY,
                (
                    stored.scope,
                    stored.node_id,
                    stored.input_hash,
                    stored.effect_key,
                    stored.tokens,
                    stored.cost_usd,
                    stored.latency_ms,
                    stored.replayed,
                    stored.recorded_at,
                    stored.execution_mode,
                    stored.run_id,
                    stored.historical_tokens,
                    stored.historical_cost_usd,
                    stored.historical_latency_ms,
                ),
            )

    def list_side_effect_telemetry(self) -> list[TelemetryRecord]:
        with self._transaction() as cursor:
            cursor.execute(_SELECT_SIDE_EFFECT_TELEMETRY)
            rows = cursor.fetchall()
        return [_effect_telemetry_from_row(row) for row in rows]


def _run_from_row(row: Sequence[Any]) -> RunRecord:
    run_id, graph_id, created_at, metadata = row
    loaded = from_jsonable(_load_json(metadata))
    if not isinstance(loaded, dict):
        raise StorageError("run metadata must be a JSON object")
    return RunRecord(
        run_id=run_id,
        graph_id=graph_id,
        created_at=_as_datetime(created_at, "created_at"),
        metadata=loaded,
    )


def _execution_from_row(row: Sequence[Any]) -> NodeExecutionRecord:
    if len(row) < 8:
        raise StorageError("node execution row is incomplete")
    run_id, node_id, input_hash, status, upstream_ids, output_hash, started_at, finished_at = row[:8]
    tokens = 0 if len(row) < 9 or row[8] is None else int(row[8])
    cost_usd = 0.0 if len(row) < 10 or row[9] is None else float(row[9])
    latency_ms = 0.0 if len(row) < 11 or row[10] is None else float(row[10])
    loaded_upstream = [] if upstream_ids is None else _load_json(upstream_ids)
    if not isinstance(loaded_upstream, list):
        raise StorageError("upstream_ids must be a JSON array")
    return NodeExecutionRecord(
        run_id=run_id,
        node_id=node_id,
        input_hash=input_hash,
        status=NodeStatus(status),
        upstream_ids=tuple(loaded_upstream),
        output_hash=output_hash,
        started_at=_as_optional_datetime(started_at, "started_at"),
        finished_at=_as_optional_datetime(finished_at, "finished_at"),
        tokens=tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )


def _artifact_from_row(row: Sequence[Any]) -> MemoizedArtifact:
    input_hash, node_id, config_version, payload, created_at = row
    return MemoizedArtifact(
        input_hash=input_hash,
        node_id=node_id,
        config_version=config_version,
        payload=_load_payload(payload),
        created_at=_as_datetime(created_at, "created_at"),
    )


def _effect_from_row(row: Sequence[Any]) -> SideEffectRecord:
    if len(row) < 12:
        raise StorageError("side-effect row is incomplete")
    (
        scope,
        node_id,
        input_hash,
        effect_key,
        status,
        receipt,
        tokens,
        cost_usd,
        latency_ms,
        started_at,
        finished_at,
        error,
    ) = row[:12]
    estimated_tokens = int(tokens) if len(row) < 13 or row[12] is None else int(row[12])
    estimated_cost = float(cost_usd) if len(row) < 14 or row[13] is None else float(row[13])
    actual_tokens = None if len(row) < 15 or row[14] is None else int(row[14])
    actual_cost = None if len(row) < 16 or row[15] is None else float(row[15])
    payload = None if receipt is None else _load_payload(receipt)
    return SideEffectRecord(
        scope=scope,
        node_id=node_id,
        input_hash=input_hash,
        effect_key=effect_key,
        status=EffectStatus(status),
        receipt=payload,
        tokens=int(tokens),
        cost_usd=float(cost_usd),
        latency_ms=float(latency_ms),
        started_at=_as_optional_datetime(started_at, "started_at"),
        finished_at=_as_optional_datetime(finished_at, "finished_at"),
        error=error,
        estimated_tokens=estimated_tokens,
        estimated_cost_usd=estimated_cost,
        actual_tokens=actual_tokens,
        actual_cost_usd=actual_cost,
    )


def _audit_from_row(row: Sequence[Any]) -> SideEffectAuditEntry:
    (
        scope,
        node_id,
        input_hash,
        effect_key,
        outcome,
        recorded_at,
        tokens,
        cost_usd,
        latency_ms,
        error,
    ) = row
    return SideEffectAuditEntry(
        scope=scope,
        node_id=node_id,
        input_hash=input_hash,
        effect_key=effect_key,
        outcome=EffectOutcome(outcome),
        recorded_at=_as_datetime(recorded_at, "recorded_at"),
        tokens=int(tokens),
        cost_usd=float(cost_usd),
        latency_ms=float(latency_ms),
        error=error,
    )


def _effect_telemetry_from_row(row: Sequence[Any]) -> TelemetryRecord:
    (
        scope,
        node_id,
        input_hash,
        effect_key,
        tokens,
        cost_usd,
        latency_ms,
        replayed,
        recorded_at,
        execution_mode,
        run_id,
        historical_tokens,
        historical_cost_usd,
        historical_latency_ms,
    ) = row
    return TelemetryRecord(
        scope=scope,
        node_id=node_id,
        input_hash=input_hash,
        effect_key=effect_key,
        tokens=int(tokens),
        cost_usd=float(cost_usd),
        latency_ms=float(latency_ms),
        replayed=bool(replayed),
        recorded_at=_as_datetime(recorded_at, "recorded_at"),
        execution_mode=execution_mode,
        run_id=run_id,
        historical_tokens=int(historical_tokens),
        historical_cost_usd=float(historical_cost_usd),
        historical_latency_ms=float(historical_latency_ms),
    )
