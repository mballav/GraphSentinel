"""Storage protocol plus in-memory and PostgreSQL backends.

Artifacts are global and keyed only by ``input_hash``, so an unchanged slice
can be replayed in a later run. Node execution rows are scoped to a run and
remember the hash and upstream ids used for that visit. Both backends
normalize JSON payloads through the canonical encoder, so a value read back
from memory matches the value read back from PostgreSQL.

``PostgresStorage`` commits the dedicated connection after each call. Install
the driver with ``pip install 'graphsentinel[postgres]'``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Protocol, runtime_checkable

from graphsentinel.core.hashing import canonical_json, from_jsonable, to_jsonable
from graphsentinel.core.models import MemoizedArtifact, NodeExecutionRecord, NodeStatus, RunRecord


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


class InMemoryStorage:
    """Process-local backend. Reads return copies with mapping keys restored."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, RunRecord] = {}
        self._executions: dict[tuple[str, str], NodeExecutionRecord] = {}
        self._artifacts: dict[str, MemoizedArtifact] = {}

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
