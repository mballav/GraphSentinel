"""SentinelEngine replay decisions for a 2-hop branching graph."""

from __future__ import annotations

import pytest

from graphsentinel import (
    ExecutionMode,
    InMemoryStorage,
    NodeStatus,
    ReplayUnavailable,
    SentinelEngine,
    StepAction,
)


def _drive(engine: SentinelEngine, calls: list[str], question: str) -> dict[str, str]:
    """fetch → explain → finalize, with quote branching off fetch."""

    fetch = engine.before_step("fetch", {"question": question}, upstream_ids=())
    if fetch.action == StepAction.REPLAY_HIT:
        docs = fetch.cached_output["docs"]
    else:
        calls.append("fetch")
        docs = question + "-docs"
        engine.after_step("fetch", {"docs": docs})

    explain = engine.before_step("explain", {"docs": docs}, upstream_ids=("fetch",))
    if explain.action == StepAction.REPLAY_HIT:
        explanation = explain.cached_output["explanation"]
    else:
        calls.append("explain")
        explanation = docs + "-why"
        engine.after_step("explain", {"explanation": explanation})

    quote = engine.before_step("quote", {"docs": docs}, upstream_ids=("fetch",))
    if quote.action == StepAction.REPLAY_HIT:
        citation = quote.cached_output["quote"]
    else:
        calls.append("quote")
        citation = docs + "-q"
        engine.after_step("quote", {"quote": citation})

    final = engine.before_step(
        "finalize",
        {"explanation": explanation},
        upstream_ids=("explain",),
    )
    if final.action == StepAction.REPLAY_HIT:
        done = final.cached_output["final"]
    else:
        calls.append("finalize")
        done = explanation + "-done"
        engine.after_step("finalize", {"final": done})

    return {"docs": docs, "explanation": explanation, "quote": citation, "final": done}


def test_live_then_exact_replay_then_partial_subgraph() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        mode=ExecutionMode.LIVE,
        config_version="v1",
    )
    calls: list[str] = []

    first = _drive(engine, calls, "battery")
    assert calls == ["fetch", "explain", "quote", "finalize"]
    assert first["final"] == "battery-docs-why-done"
    assert engine.storage.get_node_execution("run-1", "fetch").status is NodeStatus.COMPLETED  # type: ignore[union-attr]

    calls.clear()
    engine.mode = ExecutionMode.REPLAY_EXACT
    second = _drive(engine, calls, "battery")
    assert calls == []
    assert second == first
    assert engine.storage.get_node_execution("run-1", "quote").status is NodeStatus.REPLAYED  # type: ignore[union-attr]

    calls.clear()
    engine.mode = ExecutionMode.PARTIAL_REEXEC
    dirty = engine.invalidate("explain")
    assert dirty == frozenset({"explain", "finalize"})
    third = _drive(engine, calls, "battery")
    assert calls == ["explain", "finalize"]
    assert third == first
    assert engine.storage.get_node_execution("run-1", "fetch").status is NodeStatus.REPLAYED  # type: ignore[union-attr]
    assert engine.storage.get_node_execution("run-1", "explain").status is NodeStatus.COMPLETED  # type: ignore[union-attr]


def test_replay_hit_requires_matching_hash_and_a_clean_node() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        config_version="v1",
    )
    decision = engine.before_step("draft", {"prompt": "Answer."}, upstream_ids=("retrieve",))
    assert decision.action == "EXECUTE"
    engine.after_step("draft", {"text": "ok"})

    hit = engine.before_step("draft", {"prompt": "Answer."}, upstream_ids=("retrieve",))
    assert hit.action == "REPLAY_HIT"
    assert hit.cached_output == {"text": "ok"}

    changed = engine.before_step("draft", {"prompt": "Answer briefly."}, upstream_ids=("retrieve",))
    assert changed.action == "EXECUTE"
    assert changed.input_hash != hit.input_hash


def test_exact_replay_refuses_a_miss_and_an_invalidated_node() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        mode=ExecutionMode.REPLAY_EXACT,
        config_version="v1",
    )
    with pytest.raises(ReplayUnavailable, match="no stored artifact"):
        engine.before_step("fetch", {"question": "battery"})

    engine.mode = ExecutionMode.LIVE
    engine.before_step("fetch", {"question": "battery"})
    engine.after_step("fetch", {"docs": "battery-docs"})
    engine.before_step("explain", {"docs": "battery-docs"}, upstream_ids=("fetch",))
    engine.after_step("explain", {"explanation": "why"})

    engine.invalidate("fetch")
    engine.mode = ExecutionMode.REPLAY_EXACT
    with pytest.raises(ReplayUnavailable, match="invalidated"):
        engine.before_step("fetch", {"question": "battery"})


def test_partial_reexec_refuses_a_clean_node_without_an_artifact() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        mode=ExecutionMode.PARTIAL_REEXEC,
        config_version="v1",
    )
    with pytest.raises(ReplayUnavailable, match="clean node"):
        engine.before_step("fetch", {"question": "battery"})


def test_after_step_requires_an_execute_decision() -> None:
    engine = SentinelEngine(InMemoryStorage(), run_id="run-1", graph_id="support")
    with pytest.raises(RuntimeError, match="after_step"):
        engine.after_step("fetch", {"docs": "x"})
