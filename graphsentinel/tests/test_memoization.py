"""Requirement 1: hashing, causal invalidation, and hash-addressed storage."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone

import pytest

from graphsentinel import (
    INPUT_HASH_DOMAIN,
    CanonicalizationError,
    CausalGraphTracker,
    InMemoryStorage,
    MemoizedArtifact,
    NodeExecutionRecord,
    NodeStatus,
    PostgresStorage,
    RunNotFoundError,
    RunRecord,
    StorageBackend,
    canonical_json,
    compute_input_hash,
)

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)


def _run(run_id: str = "run-1", graph_id: str = "support") -> RunRecord:
    return RunRecord(run_id=run_id, graph_id=graph_id, created_at=NOW, metadata={"lane": "billing"})


def _execution(
    run_id: str,
    node_id: str,
    input_hash: str,
    upstream: tuple[str, ...] = (),
    status: NodeStatus = NodeStatus.COMPLETED,
) -> NodeExecutionRecord:
    return NodeExecutionRecord(
        run_id=run_id,
        node_id=node_id,
        input_hash=input_hash,
        status=status,
        upstream_ids=upstream,
        output_hash=f"out:{node_id}",
        started_at=NOW,
        finished_at=NOW,
    )


def _artifact(input_hash: str, node_id: str, payload: object) -> MemoizedArtifact:
    return MemoizedArtifact(
        input_hash=input_hash,
        node_id=node_id,
        config_version="cfg-1",
        payload=payload,
        created_at=NOW,
    )


class _FakeCursor:
    def __init__(self, connection: _FakeConn) -> None:
        self._connection = connection

    def execute(self, query: str, params: tuple | None = None) -> None:
        compact = " ".join(query.split())
        self._connection.executed.append((compact, params))

    def fetchone(self):
        if not self._connection.fetchone:
            return None
        return self._connection.fetchone.pop(0)

    def fetchall(self):
        if not self._connection.fetchall:
            return []
        return self._connection.fetchall.pop(0)

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class _FakeConn:
    def __init__(self, fetchone=None, fetchall=None) -> None:
        self.fetchone = list(fetchone or [])
        self.fetchall = list(fetchall or [])
        self.executed: list[tuple[str, tuple | None]] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


def _wire_chain(tracker: CausalGraphTracker, run_id: str = "run-1") -> None:
    """retrieve -> draft -> critique, and retrieve -> cite."""

    tracker.record_edge(run_id, "retrieve", "draft")
    tracker.record_edge(run_id, "draft", "critique")
    tracker.record_edge(run_id, "retrieve", "cite")


def _baseline(tracker: CausalGraphTracker, run_id: str = "run-1") -> None:
    for node_id, digest in (
        ("retrieve", "h-retrieve"),
        ("draft", "h-draft"),
        ("critique", "h-critique"),
        ("cite", "h-cite"),
    ):
        assert tracker.observe_input_hash(run_id, node_id, digest) == frozenset()


def test_order_independent_dict_hashing() -> None:
    left_inputs = {
        "prompt": "Summarize the ticket",
        "slice": {"b": 1, "a": [3, {"z": True, "y": "héllo"}]},
    }
    right_inputs = {
        "slice": {"a": [3, {"y": "héllo", "z": True}], "b": 1},
        "prompt": "Summarize the ticket",
    }
    pins_left = {"model": "small", "graph_id": "support"}
    pins_right = {"graph_id": "support", "model": "small"}

    assert canonical_json(left_inputs) == canonical_json(right_inputs)
    assert canonical_json({"b": 1, "a": {"d": 1, "c": 2}}) == (
        '{"s:a":{"s:c":2,"s:d":1},"s:b":1}'
    )

    left = compute_input_hash("draft", left_inputs, "cfg-1", pins_left)
    right = compute_input_hash("draft", right_inputs, "cfg-1", pins_right)
    assert left == right
    assert left == left.lower()
    assert len(left) == 64

    original = {"b": 1, "a": 2}
    compute_input_hash("draft", original, "cfg-1")
    assert list(original) == ["b", "a"]


def test_input_hash_preimage_is_domain_separated_and_sorted() -> None:
    raw = canonical_json(
        {
            "domain": INPUT_HASH_DOMAIN,
            "material": {
                "config_version": "cfg-1",
                "context_pins": {"graph_id": "support"},
                "node_id": "draft",
                "selected_inputs": {"b": 1, "a": [1, {"y": 2, "x": 1}]},
            },
        }
    )
    assert raw == (
        '{"s:domain":"graphsentinel.input.v2","s:material":{"s:config_version":"cfg-1",'
        '"s:context_pins":{"s:graph_id":"support"},"s:node_id":"draft",'
        '"s:selected_inputs":{"s:a":[1,{"s:x":1,"s:y":2}],"s:b":1}}}'
    )
    expected = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    digest = compute_input_hash(
        "draft",
        {"b": 1, "a": [1, {"y": 2, "x": 1}]},
        "cfg-1",
        {"graph_id": "support"},
    )
    assert digest == expected


def test_sequence_order_changes_hash_and_tuples_match_lists() -> None:
    forward = compute_input_hash("draft", {"docs": ["a", "b"]}, "cfg-1")
    backward = compute_input_hash("draft", {"docs": ["b", "a"]}, "cfg-1")
    as_tuple = compute_input_hash("draft", {"docs": ("a", "b")}, "cfg-1")
    assert forward != backward
    assert forward == as_tuple


def test_bool_does_not_collide_with_int_and_floats_are_finite() -> None:
    assert compute_input_hash("n", {"flag": True}, "v") != compute_input_hash("n", {"flag": 1}, "v")
    assert canonical_json(True) == "true"
    assert canonical_json(1) == "1"
    assert compute_input_hash("n", {"score": -0.0}, "v") == compute_input_hash("n", {"score": 0.0}, "v")
    with pytest.raises(CanonicalizationError):
        canonical_json({"score": float("nan")})
    with pytest.raises(CanonicalizationError):
        compute_input_hash("n", {"bad": object()}, "v")
    with pytest.raises(CanonicalizationError):
        canonical_json({b"a": 1})


def test_int_mapping_keys_are_order_independent_and_distinct_from_strings() -> None:
    """LangGraph state can be ``dict[int, NodeArtifact]`` merged by node id."""

    by_node_id = {
        1: {"name": "plan", "body": "outline"},
        3: {"name": "draft", "body": "text"},
    }
    reordered = {
        3: {"name": "draft", "body": "text"},
        1: {"name": "plan", "body": "outline"},
    }
    string_keys = {
        "1": {"name": "plan", "body": "outline"},
        "3": {"name": "draft", "body": "text"},
    }
    assert canonical_json(by_node_id) == canonical_json(reordered)
    assert canonical_json(by_node_id) == (
        '{"i:1":{"s:body":"outline","s:name":"plan"},'
        '"i:3":{"s:body":"text","s:name":"draft"}}'
    )
    int_hash = compute_input_hash("merge", {"artifacts": by_node_id}, "cfg-1")
    same_keys_as_floats = {1.0: by_node_id[1], 3: by_node_id[3]}
    assert int_hash == compute_input_hash("merge", {"artifacts": reordered}, "cfg-1")
    assert int_hash == compute_input_hash("merge", {"artifacts": same_keys_as_floats}, "cfg-1")
    assert int_hash != compute_input_hash("merge", {"artifacts": string_keys}, "cfg-1")
    assert canonical_json({True: "a"}) == canonical_json({1: "a"}) == canonical_json({1.0: "a"})

    storage = InMemoryStorage()
    storage.save_artifact(_artifact(int_hash, "merge", by_node_id))
    loaded = storage.get_artifact(int_hash)
    assert loaded is not None
    assert loaded.payload == by_node_id
    assert all(isinstance(key, int) and not isinstance(key, bool) for key in loaded.payload)
    assert compute_input_hash("merge", {"artifacts": loaded.payload}, "cfg-1") == int_hash


def test_config_change_changes_input_hash() -> None:
    inputs = {"prompt": "Summarize the ticket", "ticket": "T-1"}
    pins = {"graph_id": "support", "model": "small"}
    original = compute_input_hash("draft", inputs, "prompt-v1", pins)
    renamed = compute_input_hash("draft", inputs, "prompt-v2", pins)
    assert original != renamed


def test_prompt_and_upstream_slice_changes_change_input_hash() -> None:
    base = {"prompt": "Summarize the ticket", "docs": ["policy", "invoice"]}
    edited_prompt = {"prompt": "Summarize the ticket briefly", "docs": ["policy", "invoice"]}
    dropped_doc = {"prompt": "Summarize the ticket", "docs": ["policy"]}
    config = "prompt-v1"
    base_hash = compute_input_hash("draft", base, config)
    assert base_hash != compute_input_hash("draft", edited_prompt, config)
    assert base_hash != compute_input_hash("draft", dropped_doc, config)


def test_context_pins_and_node_id_partition_the_hash() -> None:
    inputs = {"docs": ["policy"]}
    bare = compute_input_hash("draft", inputs, "cfg-1")
    assert bare == compute_input_hash("draft", inputs, "cfg-1", None)
    assert bare == compute_input_hash("draft", inputs, "cfg-1", {})
    assert bare != compute_input_hash("draft", inputs, "cfg-1", {"graph_id": "support"})
    assert bare != compute_input_hash("critique", inputs, "cfg-1")
    with pytest.raises(TypeError):
        compute_input_hash("draft", ["not", "a", "mapping"], "cfg-1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_input_hash("", inputs, "cfg-1")


def test_hash_change_dirties_transitive_downstream() -> None:
    tracker = CausalGraphTracker()
    _wire_chain(tracker)
    _baseline(tracker)

    dirty = tracker.observe_input_hash("run-1", "retrieve", "h-retrieve-edited")

    assert dirty == frozenset({"retrieve", "draft", "critique", "cite"})
    assert tracker.dirty_nodes("run-1") == dirty
    assert tracker.is_dirty("run-1", "critique")
    assert tracker.last_input_hash("run-1", "retrieve") == "h-retrieve-edited"
    assert tracker.observe_input_hash("run-1", "retrieve", "h-retrieve-edited") == frozenset()
    assert tracker.dirty_nodes("run-1") == dirty


def test_explicit_invalidate_dirties_only_the_downstream_cone() -> None:
    tracker = CausalGraphTracker()
    _wire_chain(tracker)
    _baseline(tracker)

    dirty = tracker.invalidate("run-1", "draft")

    assert dirty == frozenset({"draft", "critique"})
    assert tracker.dirty_nodes("run-1") == dirty
    assert not tracker.is_dirty("run-1", "cite")
    assert not tracker.is_dirty("run-1", "retrieve")
    assert tracker.transitive_downstream("run-1", "draft") == dirty


def test_config_change_dirties_transitive_downstream() -> None:
    tracker = CausalGraphTracker()
    tracker.record_edge("run-1", "draft", "critique")
    original = compute_input_hash("draft", {"prompt": "Answer.", "ticket": "T-1"}, "prompt-v1")
    revised = compute_input_hash("draft", {"prompt": "Answer.", "ticket": "T-1"}, "prompt-v2")
    assert original != revised

    assert tracker.observe_input_hash("run-1", "draft", original) == frozenset()
    assert tracker.observe_input_hash("run-1", "critique", "h-critique") == frozenset()

    assert tracker.observe_input_hash("run-1", "draft", revised) == frozenset({"draft", "critique"})


def test_upstream_slice_change_dirties_transitive_downstream() -> None:
    tracker = CausalGraphTracker()
    tracker.record_edge("run-1", "retrieve", "draft")
    tracker.record_edge("run-1", "draft", "critique")
    full_slice = compute_input_hash(
        "draft",
        {"prompt": "Answer.", "docs": ["policy", "invoice"]},
        "prompt-v1",
    )
    trimmed_slice = compute_input_hash(
        "draft",
        {"prompt": "Answer.", "docs": ["policy"]},
        "prompt-v1",
    )
    assert full_slice != trimmed_slice

    tracker.observe_input_hash("run-1", "retrieve", "h-retrieve")
    tracker.observe_input_hash("run-1", "draft", full_slice)
    tracker.observe_input_hash("run-1", "critique", "h-critique")

    dirty = tracker.observe_input_hash("run-1", "draft", trimmed_slice)
    assert dirty == frozenset({"draft", "critique"})
    assert not tracker.is_dirty("run-1", "retrieve")


def test_diamond_join_is_dirtied_once_and_cycles_terminate() -> None:
    tracker = CausalGraphTracker()
    for upstream, downstream in (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")):
        tracker.record_edge("run-1", upstream, downstream)
    tracker.record_edge("run-1", "a", "b")

    assert tracker.invalidate("run-1", "a") == frozenset({"a", "b", "c", "d"})
    assert tracker.downstream_of("run-1", "a") == frozenset({"b", "c"})
    assert tracker.upstream_of("run-1", "d") == frozenset({"b", "c"})

    cyclic = CausalGraphTracker()
    cyclic.record_edge("run-1", "a", "b")
    cyclic.record_edge("run-1", "b", "c")
    cyclic.record_edge("run-1", "c", "a")
    assert cyclic.invalidate("run-1", "a") == frozenset({"a", "b", "c"})
    with pytest.raises(ValueError, match="itself"):
        cyclic.record_edge("run-1", "a", "a")


def test_replacing_upstream_drops_stale_edges() -> None:
    tracker = CausalGraphTracker()
    tracker.record_edge("run-1", "retrieve", "draft")
    tracker.record_edge("run-1", "faq", "draft")
    tracker.set_upstream("run-1", "draft", ["faq"])

    assert tracker.upstream_of("run-1", "draft") == frozenset({"faq"})
    assert tracker.invalidate("run-1", "retrieve") == frozenset({"retrieve"})
    assert tracker.invalidate("run-1", "faq") == frozenset({"faq", "draft"})


def test_runs_are_isolated_and_seeded_hashes_compare_on_observe() -> None:
    tracker = CausalGraphTracker()
    tracker.record_edge("run-1", "retrieve", "draft")
    tracker.seed_input_hash("run-1", "retrieve", "h1")
    tracker.seed_input_hash("run-1", "retrieve", "h1")
    with pytest.raises(ValueError, match="observe_input_hash"):
        tracker.seed_input_hash("run-1", "retrieve", "h2")

    assert tracker.observe_input_hash("run-2", "retrieve", "h2") == frozenset()
    assert tracker.invalidate("run-2", "retrieve") == frozenset({"retrieve"})

    dirty = tracker.observe_input_hash("run-1", "retrieve", "h2")
    assert dirty == frozenset({"retrieve", "draft"})
    assert tracker.dirty_nodes("run-2") == frozenset({"retrieve"})
    assert "draft" not in tracker.dirty_nodes("run-2")


def test_clear_dirty_after_recompute_and_reject_string_node_ids() -> None:
    tracker = CausalGraphTracker()
    _wire_chain(tracker)
    tracker.invalidate("run-1", "retrieve")
    tracker.clear_dirty("run-1", ["cite"])
    assert "cite" not in tracker.dirty_nodes("run-1")
    assert tracker.is_dirty("run-1", "draft")

    tracker.clear_dirty("run-1")
    assert tracker.dirty_nodes("run-1") == frozenset()
    with pytest.raises(TypeError):
        tracker.clear_dirty("run-1", "draft")  # type: ignore[arg-type]


def test_inmemory_storage_contract() -> None:
    _assert_storage_contract(InMemoryStorage())


def test_artifact_mutation_does_not_alias_storage() -> None:
    storage = InMemoryStorage()
    payload = {"answer": "yes", "docs": ["a"]}
    digest = compute_input_hash("draft", {"b": 1, "a": 2}, "cfg-1")
    same = compute_input_hash("draft", {"a": 2, "b": 1}, "cfg-1")
    assert digest == same

    storage.save_artifact(_artifact(digest, "draft", payload))
    payload["answer"] = "no"
    loaded = storage.get_artifact(same)
    assert loaded is not None
    assert loaded.payload == {"answer": "yes", "docs": ["a"]}
    loaded.payload["answer"] = "mutated"
    again = storage.get_artifact(digest)
    assert again is not None
    assert again.payload["answer"] == "yes"


def test_upstream_slice_change_keeps_old_artifact_and_dirties_downstream() -> None:
    storage = InMemoryStorage()
    tracker = CausalGraphTracker()
    storage.save_run(_run())
    tracker.record_edge("run-1", "retrieve", "draft")
    tracker.record_edge("run-1", "draft", "critique")

    retrieve_hash = compute_input_hash("retrieve", {"query": "battery"}, "cfg-1")
    assert tracker.observe_input_hash("run-1", "retrieve", retrieve_hash) == frozenset()
    storage.save_artifact(_artifact(retrieve_hash, "retrieve", {"docs": ["a", "b"]}))
    storage.save_node_execution(_execution("run-1", "retrieve", retrieve_hash))

    draft_hash = compute_input_hash(
        "draft",
        {"docs": ["a", "b"], "prompt": "answer"},
        "cfg-1",
    )
    critique_hash = compute_input_hash("critique", {"draft": "ok"}, "cfg-1")
    tracker.observe_input_hash("run-1", "draft", draft_hash)
    tracker.observe_input_hash("run-1", "critique", critique_hash)
    storage.save_artifact(_artifact(draft_hash, "draft", {"text": "ok"}))
    storage.save_node_execution(_execution("run-1", "draft", draft_hash, ("retrieve",)))

    changed_hash = compute_input_hash("retrieve", {"query": "battery safety"}, "cfg-1")
    dirty = tracker.observe_input_hash("run-1", "retrieve", changed_hash)
    assert dirty == frozenset({"retrieve", "draft", "critique"})
    assert storage.get_artifact(retrieve_hash) is not None
    assert storage.get_artifact(retrieve_hash).payload == {"docs": ["a", "b"]}  # type: ignore[union-attr]
    assert storage.get_artifact(changed_hash) is None

    storage.save_artifact(_artifact(changed_hash, "retrieve", {"docs": ["a"]}))
    storage.save_node_execution(_execution("run-1", "retrieve", changed_hash))
    current = storage.get_node_execution("run-1", "retrieve")
    assert current is not None
    assert current.input_hash == changed_hash
    assert storage.get_artifact(changed_hash) is not None
    assert storage.get_artifact(changed_hash).payload == {"docs": ["a"]}  # type: ignore[union-attr]
    assert storage.get_artifact(draft_hash) is not None
    assert storage.get_artifact(draft_hash).payload == {"text": "ok"}  # type: ignore[union-attr]


def test_storage_backend_runtime_check_and_model_guards() -> None:
    assert isinstance(InMemoryStorage(), StorageBackend)
    with pytest.raises(ValueError):
        RunRecord(run_id="", graph_id="g", created_at=NOW)
    with pytest.raises(TypeError):
        NodeExecutionRecord(
            run_id="run-1",
            node_id="draft",
            input_hash="h1",
            status=NodeStatus.COMPLETED,
            upstream_ids="draft",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        NodeExecutionRecord(
            run_id="run-1",
            node_id="draft",
            input_hash="h1",
            status=NodeStatus.FAILED,
            started_at=datetime(2026, 11, 24, 13, 0, tzinfo=timezone.utc),
            finished_at=NOW,
        )
    assert NodeExecutionRecord(
        run_id="run-1",
        node_id="draft",
        input_hash="h1",
        status="replayed",  # type: ignore[arg-type]
    ).status is NodeStatus.REPLAYED


def _assert_storage_contract(storage: StorageBackend) -> None:
    assert storage.get_run("run-1") is None
    storage.save_run(_run())
    stored_run = storage.get_run("run-1")
    assert stored_run == RunRecord(
        run_id="run-1",
        graph_id="support",
        created_at=NOW,
        metadata={"lane": "billing"},
    )

    replaced = RunRecord(
        run_id="run-1",
        graph_id="support",
        created_at=NOW,
        metadata={"lane": "refunds", "nested": {"b": 1, "a": True}},
    )
    storage.save_run(replaced)
    assert storage.get_run("run-1") == RunRecord(
        run_id="run-1",
        graph_id="support",
        created_at=NOW,
        metadata={"lane": "refunds", "nested": {"a": True, "b": 1}},
    )

    with pytest.raises(RunNotFoundError):
        storage.save_node_execution(_execution("missing", "draft", "h1"))
    with pytest.raises(RunNotFoundError):
        storage.get_node_execution("missing", "draft")
    with pytest.raises(RunNotFoundError):
        storage.list_node_executions("missing")

    assert storage.get_node_execution("run-1", "draft") is None
    storage.save_node_execution(_execution("run-1", "draft", "h-draft", ("retrieve",)))
    storage.save_node_execution(_execution("run-1", "retrieve", "h-retrieve"))
    storage.save_node_execution(_execution("run-1", "draft", "h-draft-v2", ("retrieve", "faq")))

    current = storage.get_node_execution("run-1", "draft")
    assert current is not None
    assert current.input_hash == "h-draft-v2"
    assert current.upstream_ids == ("retrieve", "faq")
    assert [record.node_id for record in storage.list_node_executions("run-1")] == [
        "draft",
        "retrieve",
    ]

    digest = compute_input_hash("draft", {"docs": ["policy"], "prompt": "Answer."}, "cfg-1")
    assert storage.get_artifact(digest) is None
    storage.save_artifact(_artifact(digest, "draft", {"text": "first", "refs": [1, {"b": 2, "a": 1}]}))
    storage.save_artifact(_artifact(digest, "draft", {"text": "second"}))
    loaded = storage.get_artifact(digest)
    assert loaded is not None
    assert loaded.payload == {"text": "second"}
    assert loaded.node_id == "draft"
    storage.save_artifact(_artifact("hash-text", "draft", "plain answer"))
    text_artifact = storage.get_artifact("hash-text")
    assert text_artifact is not None
    assert text_artifact.payload == "plain answer"

    storage.delete_artifact(digest)
    assert storage.get_artifact(digest) is None
    storage.delete_artifact(digest)

    with pytest.raises(CanonicalizationError):
        storage.save_artifact(_artifact("h-bad", "draft", {"bad": object()}))

    from graphsentinel.core.effects import EffectStatus, SideEffectRecord

    pending = SideEffectRecord(
        scope="run-1",
        node_id="draft",
        input_hash="h-draft",
        effect_key="s3.put",
        status=EffectStatus.PENDING,
        started_at=NOW,
    )
    assert storage.try_begin_side_effect(pending) is True
    assert storage.try_begin_side_effect(pending) is False
    storage.save_side_effect(
        SideEffectRecord(
            scope="run-1",
            node_id="draft",
            input_hash="h-draft",
            effect_key="s3.put",
            status=EffectStatus.COMMITTED,
            receipt={"uri": "s3://bucket/obj"},
            tokens=3,
            cost_usd=0.01,
            started_at=NOW,
            finished_at=NOW,
        )
    )
    storage.release_side_effect_claim("run-1", "draft", "h-draft", "s3.put")
    loaded_effect = storage.get_side_effect("run-1", "draft", "h-draft", "s3.put")
    assert loaded_effect is not None
    assert loaded_effect.status is EffectStatus.COMMITTED
    assert loaded_effect.receipt == {"uri": "s3://bucket/obj"}
    assert storage.try_begin_side_effect(pending) is False


def test_postgres_schema_upserts_and_row_mapping() -> None:
    connection = _FakeConn()
    storage = PostgresStorage(connection)
    assert isinstance(storage, StorageBackend)
    storage.ensure_schema()
    schema_sql = " ".join(sql for sql, _params in connection.executed)
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_runs" in schema_sql
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_node_executions" in schema_sql
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_artifacts" in schema_sql
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_side_effects" in schema_sql
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_side_effect_audit" in schema_sql
    assert "CREATE TABLE IF NOT EXISTS graphsentinel_side_effect_telemetry" in schema_sql
    assert "graphsentinel_artifacts" in schema_sql
    assert "input_hash TEXT PRIMARY KEY" in schema_sql
    assert connection.commits == 1

    storage.save_run(_run())
    upsert = connection.executed[-1]
    assert "ON CONFLICT (run_id)" in upsert[0]
    assert upsert[1] is not None
    assert upsert[1][0] == "run-1"
    assert '"s:lane":"billing"' in upsert[1][3]

    hostile = "draft'; DROP TABLE graphsentinel_runs;--"
    connection.fetchone.append((1,))
    storage.save_node_execution(_execution("run-1", hostile, "hash-1", ("retrieve",)))
    statement, params = connection.executed[-1]
    assert "ON CONFLICT (run_id, node_id)" in statement
    assert hostile not in statement
    assert params is not None
    assert params[1] == hostile
    assert params[2] == "hash-1"
    assert params[4] == '["retrieve"]'

    connection.fetchone.append(
        (
            "run-1",
            "support",
            NOW,
            '{"s:lane":"billing","s:nested":{"s:a":true,"s:b":1}}',
        )
    )
    loaded_run = storage.get_run("run-1")
    assert loaded_run == RunRecord(
        run_id="run-1",
        graph_id="support",
        created_at=NOW,
        metadata={"lane": "billing", "nested": {"a": True, "b": 1}},
    )

    connection.fetchone.append(None)
    with pytest.raises(RunNotFoundError) as caught:
        storage.get_node_execution("missing-run", "draft")
    assert caught.value.run_id == "missing-run"
    assert connection.rollbacks == 1

    connection.fetchone.extend(
        [
            (1,),
            ("run-1", hostile, "hash-1", "completed", '["retrieve"]', "out:draft", NOW, None),
        ]
    )
    execution = storage.get_node_execution("run-1", hostile)
    assert execution == NodeExecutionRecord(
        run_id="run-1",
        node_id=hostile,
        input_hash="hash-1",
        status=NodeStatus.COMPLETED,
        upstream_ids=("retrieve",),
        output_hash="out:draft",
        started_at=NOW,
        finished_at=None,
    )

    digest = compute_input_hash("draft", {"a": 1, "b": 2}, "cfg-1")
    storage.save_artifact(_artifact(digest, "draft", {"text": "ok", "n": 1}))
    artifact_sql, artifact_params = connection.executed[-1]
    assert "ON CONFLICT (input_hash)" in artifact_sql
    assert digest not in artifact_sql
    assert artifact_params is not None
    assert artifact_params[0] == digest
    assert artifact_params[3] == '[{"s:n":1,"s:text":"ok"}]'

    connection.fetchone.append((digest, "draft", "cfg-1", [{"s:n": 1, "s:text": "ok"}], NOW))
    assert storage.get_artifact(digest) == _artifact(digest, "draft", {"text": "ok", "n": 1})

    connection.fetchone.append(
        ("hash-artifacts", "merge", "cfg-1", [{"i:1": {"s:name": "plan"}}], NOW)
    )
    restored = storage.get_artifact("hash-artifacts")
    assert restored is not None
    assert restored.payload == {1: {"name": "plan"}}
    assert type(next(iter(restored.payload))) is int

    connection.fetchone.append(("hash-text", "draft", "cfg-1", '["plain answer"]', NOW))
    assert storage.get_artifact("hash-text") == _artifact("hash-text", "draft", "plain answer")

    storage.delete_artifact(digest)
    assert connection.executed[-1][0].startswith("DELETE FROM graphsentinel_artifacts")
    assert connection.executed[-1][1] == (digest,)

    from graphsentinel.core.effects import EffectStatus, SideEffectRecord

    storage.save_side_effect(
        SideEffectRecord(
            scope="run-1",
            node_id="draft",
            input_hash="h-draft",
            effect_key="s3.put",
            status=EffectStatus.COMMITTED,
            receipt={"uri": "s3://bucket/obj"},
            tokens=3,
            cost_usd=0.01,
            started_at=NOW,
            finished_at=NOW,
        )
    )
    effect_sql, effect_params = connection.executed[-1]
    assert "INSERT INTO graphsentinel_side_effects" in effect_sql
    assert "s3.put" not in effect_sql
    assert effect_params is not None
    assert effect_params[3] == "s3.put"
    connection.fetchone.append(
        (
            "run-1",
            "draft",
            "h-draft",
            "s3.put",
            "committed",
            [{"s:uri": "s3://bucket/obj"}],
            3,
            0.01,
            0.0,
            NOW,
            NOW,
            None,
        )
    )
    loaded_effect = storage.get_side_effect("run-1", "draft", "h-draft", "s3.put")
    assert loaded_effect is not None
    assert loaded_effect.receipt == {"uri": "s3://bucket/obj"}
    assert loaded_effect.tokens == 3

    with storage:
        pass
    assert connection.closed


def test_postgres_connect_reports_missing_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object):
        if name == "psycopg" or name.startswith("psycopg."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ImportError, match="graphsentinel\\[postgres\\]"):
        PostgresStorage.connect("postgresql://localhost/graphsentinel")


@pytest.mark.skipif(
    not os.getenv("GRAPH_SENTINEL_POSTGRES_DSN"),
    reason="Set GRAPH_SENTINEL_POSTGRES_DSN to exercise PostgreSQL.",
)
def test_postgres_storage_contract() -> None:
    dsn = os.environ["GRAPH_SENTINEL_POSTGRES_DSN"]
    with PostgresStorage.connect(dsn) as storage:
        _assert_storage_contract(storage)
