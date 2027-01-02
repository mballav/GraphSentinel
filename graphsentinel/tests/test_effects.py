"""Replay-safe side effects: duplicate suppression, retry safety, rollback."""

from __future__ import annotations

import pytest

from graphsentinel import (
    BudgetPolicy,
    EffectOutcome,
    EffectStatus,
    ExecutionMode,
    InMemoryStorage,
    NodeStatus,
    SentinelEngine,
    SideEffectGuard,
    SideEffectLedger,
    StepAction,
    current_effect_guard,
)
from graphsentinel.adapters.langgraph import LangGraphAdapter


def _guard(
    ledger: SideEffectLedger | None = None,
    *,
    scope: str = "run-1",
    node_id: str = "write",
    input_hash: str = "hash-a",
    mode: str = "LIVE",
) -> tuple[SideEffectLedger, SideEffectGuard]:
    store = ledger or SideEffectLedger()
    return store, SideEffectGuard(
        store,
        scope=scope,
        node_id=node_id,
        input_hash=input_hash,
        mode=mode,
    )


def test_duplicate_suppression_returns_the_committed_receipt() -> None:
    ledger, guard = _guard()
    calls = {"n": 0}

    def put() -> dict[str, str]:
        calls["n"] += 1
        return {"etag": "abc", "key": "s3://bucket/obj"}

    first = guard.run_effect("s3.put", put, tokens=12, cost_usd=0.02)
    second = guard.run_effect("s3.put", put, tokens=12, cost_usd=0.02)

    assert first == {"etag": "abc", "key": "s3://bucket/obj"}
    assert second == first
    assert calls["n"] == 1
    record = ledger.get("run-1", "write", "hash-a", "s3.put")
    assert record is not None
    assert record.status is EffectStatus.COMMITTED
    assert record.receipt == first
    outcomes = [entry.outcome for entry in ledger.audit_log()]
    assert outcomes == [EffectOutcome.EXECUTED, EffectOutcome.REPLAYED]
    assert ledger.charged_tokens() == 12
    assert ledger.charged_cost_usd() == 0.02
    replay_rows = [row for row in ledger.telemetry() if row.replayed]
    assert len(replay_rows) == 1
    assert replay_rows[0].tokens == 12


def test_retry_reuses_committed_effects_and_runs_only_new_ones() -> None:
    ledger = SideEffectLedger()
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        effects=ledger,
        budget_policy=BudgetPolicy(
            max_tokens=100,
            max_cost_usd=1.0,
            max_latency_ms=10_000,
        ),
    )
    writes: list[str] = []

    def attempt(*, fail_after_write: bool) -> dict[str, str]:
        decision = engine.before_step(
            "publish",
            {"doc": "policy"},
            estimated_tokens=20,
            estimated_cost_usd=0.2,
        )
        assert decision.action is StepAction.EXECUTE
        guard = engine.pending_effect_guard("publish")
        assert guard is not None

        def write() -> dict[str, str]:
            writes.append("s3")
            return {"uri": "s3://bucket/policy"}

        receipt = guard.run_effect("s3.put", write, tokens=8, cost_usd=0.05)
        if fail_after_write:
            engine.fail_step("publish")
            raise RuntimeError("tool timeout")
        engine.after_step("publish", {"uri": receipt["uri"]})
        return receipt

    with pytest.raises(RuntimeError, match="tool timeout"):
        attempt(fail_after_write=True)

    assert writes == ["s3"]
    assert engine.storage.get_node_execution("run-1", "publish").status is NodeStatus.FAILED  # type: ignore[union-attr]
    assert engine.budget is not None
    assert engine.budget.committed_tokens() == 0

    engine.mode = ExecutionMode.PARTIAL_REEXEC
    engine.invalidate("publish")
    receipt = attempt(fail_after_write=False)

    assert receipt == {"uri": "s3://bucket/policy"}
    assert writes == ["s3"]
    assert engine.storage.get_node_execution("run-1", "publish").status is NodeStatus.COMPLETED  # type: ignore[union-attr]
    assert ledger.charged_tokens() == 8
    assert engine.budget.committed_tokens() == 0
    outcomes = [entry.outcome for entry in ledger.audit_log()]
    assert outcomes == [EffectOutcome.EXECUTED, EffectOutcome.REPLAYED]


def test_failure_rollback_does_not_commit_and_allows_retry() -> None:
    ledger, guard = _guard()
    calls = {"n": 0}

    def boom() -> str:
        calls["n"] += 1
        raise ConnectionError("upstream reset")

    with pytest.raises(ConnectionError, match="upstream reset"):
        guard.run_effect("http.post", boom, tokens=5, cost_usd=0.01)

    record = ledger.get("run-1", "write", "hash-a", "http.post")
    assert record is not None
    assert record.status is EffectStatus.FAILED
    assert record.receipt is None
    assert ledger.charged_tokens() == 0
    assert ledger.audit_log()[-1].outcome is EffectOutcome.ROLLED_BACK

    def ok() -> str:
        calls["n"] += 1
        return "accepted"

    retry_guard = SideEffectGuard(
        ledger,
        scope="run-1",
        node_id="write",
        input_hash="hash-a",
        mode="LIVE",
    )
    assert retry_guard.run_effect("http.post", ok, tokens=5, cost_usd=0.01) == "accepted"
    assert calls["n"] == 2
    committed = ledger.get("run-1", "write", "hash-a", "http.post")
    assert committed is not None
    assert committed.status is EffectStatus.COMMITTED
    assert committed.receipt == "accepted"
    assert ledger.charged_tokens() == 5


def test_keys_are_partitioned_by_scope_node_hash_and_effect() -> None:
    ledger = SideEffectLedger()
    calls: list[str] = []

    def run(scope: str, node_id: str, input_hash: str, effect_key: str) -> str:
        guard = SideEffectGuard(
            ledger,
            scope=scope,
            node_id=node_id,
            input_hash=input_hash,
            mode="LIVE",
        )

        def fn() -> str:
            calls.append(effect_key)
            return f"{scope}:{node_id}:{input_hash}:{effect_key}"

        return guard.run_effect(effect_key, fn)

    first = run("run-1", "write", "hash-a", "db.insert")
    assert run("run-1", "write", "hash-a", "db.insert") == first
    run("run-2", "write", "hash-a", "db.insert")
    run("run-1", "other", "hash-a", "db.insert")
    run("run-1", "write", "hash-b", "db.insert")
    run("run-1", "write", "hash-a", "db.update")
    assert calls == ["db.insert", "db.insert", "db.insert", "db.insert", "db.update"]


def test_replay_scope_lets_a_later_run_reuse_receipts() -> None:
    ledger = SideEffectLedger()
    original = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        effects=ledger,
    )
    decision = original.before_step("tool", {"q": "battery"})
    guard = original.pending_effect_guard("tool")
    assert decision.action is StepAction.EXECUTE
    assert guard is not None
    calls = {"n": 0}

    def invoke() -> dict[str, int]:
        calls["n"] += 1
        return {"hits": 3}

    guard.run_effect("search", invoke, tokens=4, cost_usd=0.01)
    original.after_step("tool", {"hits": 3})

    replay = SentinelEngine(
        InMemoryStorage(),
        run_id="run-2",
        graph_id="support",
        mode=ExecutionMode.LIVE,
        replay_scope="run-1",
        effects=ledger,
    )
    replay.before_step("tool", {"q": "battery"})
    replay_guard = replay.pending_effect_guard("tool")
    assert replay_guard is not None
    receipt = replay_guard.run_effect("search", invoke, tokens=4, cost_usd=0.01)
    replay.after_step("tool", receipt)

    assert receipt == {"hits": 3}
    assert calls["n"] == 1
    assert ledger.charged_tokens() == 4


def test_replay_hit_does_not_charge_budget_or_run_effects() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        budget_policy=BudgetPolicy(
            max_tokens=100,
            max_cost_usd=1.0,
            max_latency_ms=10_000,
        ),
    )
    engine.before_step(
        "fetch",
        {"q": "battery"},
        estimated_tokens=10,
        estimated_cost_usd=0.1,
    )
    guard = engine.pending_effect_guard("fetch")
    assert guard is not None
    guard.run_effect("search", lambda: {"docs": ["a"]}, tokens=10, cost_usd=0.1)
    engine.after_step("fetch", {"docs": ["a"]})
    assert engine.budget is not None
    assert engine.budget.committed_tokens() == 10

    engine.mode = ExecutionMode.REPLAY_EXACT
    hit = engine.before_step(
        "fetch",
        {"q": "battery"},
        estimated_tokens=10,
        estimated_cost_usd=0.1,
    )
    assert hit.action is StepAction.REPLAY_HIT
    assert engine.pending_effect_guard("fetch") is None
    assert engine.budget.committed_tokens() == 10
    assert engine.effects.charged_tokens() == 10


def test_adapter_binds_effect_guard_and_fail_step_on_error() -> None:
    engine = SentinelEngine(InMemoryStorage(), run_id="lg-fx", graph_id="support")
    adapter = LangGraphAdapter(engine)
    calls = {"n": 0}
    attempts = {"n": 0}

    def writer(state: dict[str, str]) -> dict[str, str]:
        guard = current_effect_guard()
        assert guard is not None

        def put() -> str:
            calls["n"] += 1
            return "s3://bucket/" + state["doc"]

        uri = guard.run_effect("s3.put", put)
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("partial write")
        return {"uri": uri}

    wrapped = adapter.wrap_node("writer", writer, reads=("doc",))
    with pytest.raises(RuntimeError, match="partial write"):
        wrapped({"doc": "policy"})
    assert calls["n"] == 1
    assert engine.storage.get_node_execution("lg-fx", "writer").status is NodeStatus.FAILED  # type: ignore[union-attr]

    result = wrapped({"doc": "policy"})
    assert result == {"uri": "s3://bucket/policy"}
    assert calls["n"] == 1


def test_fail_step_requires_an_execute_decision() -> None:
    engine = SentinelEngine(InMemoryStorage(), run_id="run-1", graph_id="support")
    with pytest.raises(RuntimeError, match="fail_step"):
        engine.fail_step("fetch")


def test_storage_backed_ledger_survives_a_new_engine_on_the_same_backend() -> None:
    storage = InMemoryStorage()
    calls = {"n": 0}

    def write() -> dict[str, str]:
        calls["n"] += 1
        return {"uri": "s3://bucket/policy"}

    first = SentinelEngine(storage, run_id="run-1", graph_id="support")
    first.before_step("publish", {"doc": "policy"})
    guard = first.pending_effect_guard("publish")
    assert guard is not None
    receipt = guard.run_effect("s3.put", write, tokens=4, cost_usd=0.02)
    first.fail_step("publish")
    assert calls["n"] == 1
    stored = storage.get_side_effect(first.replay_scope, "publish", guard.input_hash, "s3.put")
    assert stored is not None
    assert stored.receipt == {"uri": "s3://bucket/policy"}

    second = SentinelEngine(
        storage,
        run_id="run-2",
        graph_id="support",
        replay_scope="run-1",
    )
    second.before_step("publish", {"doc": "policy"})
    retry = second.pending_effect_guard("publish")
    assert retry is not None
    reused = retry.run_effect("s3.put", write, tokens=4, cost_usd=0.02)
    second.after_step("publish", reused)
    assert reused == {"uri": "s3://bucket/policy"}
    assert calls["n"] == 1
    assert second.effects.charged_tokens() == 4
    outcomes = [entry.outcome for entry in second.effects.audit_log()]
    assert EffectOutcome.EXECUTED in outcomes
    assert EffectOutcome.REPLAYED in outcomes


def test_report_usage_stores_actuals_and_keeps_estimates() -> None:
    ledger, guard = _guard()

    def complete() -> dict[str, int]:
        return {"ok": 1}

    guard.run_effect("llm.complete", complete, tokens=20, cost_usd=0.04)
    record = ledger.get("run-1", "write", "hash-a", "llm.complete")
    assert record is not None
    assert record.estimated_tokens == 20
    assert record.estimated_cost_usd == 0.04
    assert record.actual_tokens is None
    assert record.tokens == 20
    assert record.latency_ms >= 0.0

    guard.report_usage("llm.complete", tokens=13, cost_usd=0.025)
    updated = ledger.get("run-1", "write", "hash-a", "llm.complete")
    assert updated is not None
    assert updated.estimated_tokens == 20
    assert updated.actual_tokens == 13
    assert updated.actual_cost_usd == 0.025
    assert updated.tokens == 13
    assert updated.cost_usd == 0.025
    assert ledger.charged_tokens() == 13
    assert ledger.charged_cost_usd() == 0.025
    assert guard.charged_tokens == 13

    replay = SideEffectGuard(
        ledger,
        scope="run-1",
        node_id="write",
        input_hash="hash-a",
        mode="REPLAY_EXACT",
    )
    replay.run_effect("llm.complete", complete, tokens=20, cost_usd=0.04)
    with pytest.raises(RuntimeError, match="replayed"):
        replay.report_usage("llm.complete", tokens=13, cost_usd=0.025)
    assert ledger.charged_tokens() == 13


def test_engine_settles_from_effect_actuals_when_node_does_not_report() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-actual",
        graph_id="support",
        budget_policy=BudgetPolicy(
            max_tokens=100,
            max_cost_usd=1.0,
            max_latency_ms=10_000,
        ),
    )
    engine.before_step(
        "fetch",
        {"q": "battery"},
        estimated_tokens=20,
        estimated_cost_usd=0.2,
    )
    effect = engine.pending_effect_guard("fetch")
    assert effect is not None
    effect.run_effect("search", lambda: {"docs": ["a"]}, tokens=20, cost_usd=0.2)
    effect.report_usage("search", tokens=11, cost_usd=0.11)
    live = engine.after_step("fetch", {"docs": ["a"]})
    assert live.tokens == 11
    assert live.cost_usd == 0.11
    assert engine.budget is not None
    assert engine.budget.committed_tokens() == 11
    stored = engine.storage.get_side_effect(
        engine.replay_scope,
        "fetch",
        live.input_hash,
        "search",
    )
    assert stored is not None
    assert stored.estimated_tokens == 20
    assert stored.actual_tokens == 11
    assert stored.tokens == 11


def test_new_effect_still_executes_during_partial_reexec() -> None:
    ledger = SideEffectLedger()
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        effects=ledger,
    )
    engine.before_step("publish", {"doc": "v1"})
    guard = engine.pending_effect_guard("publish")
    assert guard is not None
    guard.run_effect("s3.put", lambda: {"uri": "s3://v1"})
    engine.after_step("publish", {"uri": "s3://v1"})

    engine.mode = ExecutionMode.PARTIAL_REEXEC
    engine.invalidate("publish")
    decision = engine.before_step("publish", {"doc": "v2"})
    assert decision.action is StepAction.EXECUTE
    retry = engine.pending_effect_guard("publish")
    assert retry is not None
    receipt = retry.run_effect("s3.put", lambda: {"uri": "s3://v2"})
    engine.after_step("publish", receipt)
    assert receipt == {"uri": "s3://v2"}
    assert ledger.get("run-1", "publish", decision.input_hash, "s3.put") is not None
