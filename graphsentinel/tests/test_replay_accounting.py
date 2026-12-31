"""Replay telemetry, non-charging, and run diffs for engine and adapters."""

import asyncio

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from graphsentinel import (
    BudgetPolicy,
    ExecutionMode,
    InMemoryStorage,
    NodeStatus,
    SentinelEngine,
    StepAction,
    current_budget_guard,
    current_effect_guard,
    diff_runs,
)
from graphsentinel.adapters.langgraph import LangGraphAdapter
from graphsentinel.adapters.llamaindex import LlamaIndexAdapter


def _policy() -> BudgetPolicy:
    return BudgetPolicy(
        max_tokens=200,
        max_cost_usd=2.0,
        max_latency_ms=30_000,
        synthesis_reserve_tokens=0,
        synthesis_reserve_cost=0.0,
    )


def test_replay_hit_records_replayed_telemetry_and_charges_nothing() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="run-1",
        graph_id="support",
        budget_policy=_policy(),
    )
    decision = engine.before_step(
        "fetch",
        {"q": "battery"},
        estimated_tokens=10,
        estimated_cost_usd=0.1,
    )
    assert decision.action is StepAction.EXECUTE
    guard = engine.pending_guard("fetch")
    effect = engine.pending_effect_guard("fetch")
    assert guard is not None and effect is not None
    effect.run_effect("search", lambda: {"docs": ["a"]}, tokens=10, cost_usd=0.1)
    guard.report_usage(tokens=10, cost_usd=0.1)
    live = engine.after_step("fetch", {"docs": ["a"]})
    assert live.tokens == 10
    assert live.cost_usd == 0.1
    assert engine.budget is not None
    charged = engine.budget.committed_tokens()
    live_summary = engine.run_summary()

    engine.mode = ExecutionMode.REPLAY_EXACT
    hit = engine.before_step(
        "fetch",
        {"q": "battery"},
        estimated_tokens=10,
        estimated_cost_usd=0.1,
    )
    assert hit.action is StepAction.REPLAY_HIT
    replay_rows = [row for row in engine.telemetry() if row.execution_mode == "REPLAYED"]
    assert len(replay_rows) == 1
    assert replay_rows[0].tokens == 0
    assert replay_rows[0].cost_usd == 0.0
    assert replay_rows[0].historical_tokens == 10
    assert replay_rows[0].historical_cost_usd == 0.1
    stored = engine.storage.get_node_execution("run-1", "fetch")
    assert stored is not None
    assert stored.status is NodeStatus.REPLAYED
    assert stored.tokens == 10
    assert stored.cost_usd == 0.1
    assert stored.latency_ms == live.latency_ms
    assert engine.budget.committed_tokens() == charged
    assert engine.budget.saved_tokens() == 10

    replay_summary = engine.run_summary()
    assert replay_summary.replayed_nodes == ("fetch",)
    assert replay_summary.side_effects_skipped == 1
    delta = diff_runs(live_summary, replay_summary)
    assert delta.replayed_nodes == ("fetch",)
    assert delta.tokens_charged_delta == 0
    assert delta.tokens_saved == 10
    assert delta.side_effects_skipped == 1


class _State(TypedDict, total=False):
    question: str
    docs: str
    final: str


def test_langgraph_replay_skips_side_effects_and_does_not_double_charge() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="lg-replay",
        graph_id="support",
        budget_policy=_policy(),
    )
    adapter = LangGraphAdapter(engine)
    calls = {"fetch": 0, "answer": 0, "search": 0, "write": 0}

    def fetch(state: _State) -> dict[str, str]:
        calls["fetch"] += 1
        effect = current_effect_guard()
        budget = current_budget_guard()
        assert effect is not None and budget is not None

        def search() -> str:
            calls["search"] += 1
            return state["question"] + "-docs"

        docs = effect.run_effect("search", search, tokens=12, cost_usd=0.12)
        budget.report_usage(tokens=12, cost_usd=0.12)
        return {"docs": docs}

    def answer(state: _State) -> dict[str, str]:
        calls["answer"] += 1
        effect = current_effect_guard()
        budget = current_budget_guard()
        assert effect is not None and budget is not None

        def write() -> str:
            calls["write"] += 1
            return state["docs"] + "-done"

        final = effect.run_effect("s3.put", write, tokens=8, cost_usd=0.08)
        budget.report_usage(tokens=8, cost_usd=0.08)
        return {"final": final}

    graph = StateGraph(_State)
    graph.add_node(
        "fetch",
        adapter.wrap_node(
            "fetch",
            fetch,
            reads=("question",),
            estimated_tokens=12,
            estimated_cost_usd=0.12,
        ),
    )
    graph.add_node(
        "answer",
        adapter.wrap_node(
            "answer",
            answer,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=8,
            estimated_cost_usd=0.08,
            is_synthesis=True,
        ),
    )
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "answer")
    graph.add_edge("answer", END)
    app = graph.compile()

    first = app.invoke({"question": "battery"})
    assert first["final"] == "battery-docs-done"
    assert calls == {"fetch": 1, "answer": 1, "search": 1, "write": 1}
    assert engine.budget is not None
    charged_tokens = engine.budget.committed_tokens()
    charged_cost = engine.budget.committed_cost_usd()
    live_summary = engine.run_summary()
    assert live_summary.live_nodes == ("answer", "fetch")
    fetch_live = engine.storage.get_node_execution("lg-replay", "fetch")
    assert fetch_live is not None
    assert fetch_live.tokens == 12

    engine.mode = ExecutionMode.REPLAY_EXACT
    second = app.invoke({"question": "battery"})
    assert second["final"] == first["final"]
    assert calls == {"fetch": 1, "answer": 1, "search": 1, "write": 1}
    assert engine.budget.committed_tokens() == charged_tokens
    assert engine.budget.committed_cost_usd() == charged_cost
    replay_rows = [row for row in engine.telemetry() if row.execution_mode == "REPLAYED"]
    assert {row.node_id for row in replay_rows} == {"fetch", "answer"}
    assert all(row.tokens == 0 and row.cost_usd == 0.0 for row in replay_rows)
    fetch_replayed = engine.storage.get_node_execution("lg-replay", "fetch")
    assert fetch_replayed is not None
    assert fetch_replayed.status is NodeStatus.REPLAYED
    assert fetch_replayed.tokens == 12
    assert fetch_replayed.cost_usd == 0.12

    replay_summary = engine.run_summary()
    delta = diff_runs(live_summary, replay_summary)
    assert delta.replayed_nodes == ("answer", "fetch")
    assert delta.live_nodes == ()
    assert delta.side_effects_skipped == 2
    assert delta.tokens_charged_delta == 0
    assert delta.cost_usd_charged_delta == 0.0
    assert delta.tokens_saved == 20


def test_llamaindex_replay_skips_side_effects_and_does_not_double_charge() -> None:
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="li-replay",
        graph_id="support",
        budget_policy=_policy(),
    )
    adapter = LlamaIndexAdapter(engine)
    calls = {"fetch": 0, "answer": 0, "search": 0, "write": 0}

    class DocsEvent(Event):
        docs: str

    class ReplayFlow(Workflow):
        @step
        @adapter.wrap_step(
            node_id="fetch",
            reads=("topic",),
            estimated_tokens=12,
            estimated_cost_usd=0.12,
        )
        async def fetch(self, ev: StartEvent) -> DocsEvent:
            calls["fetch"] += 1
            effect = current_effect_guard()
            budget = current_budget_guard()
            assert effect is not None and budget is not None

            def search() -> str:
                calls["search"] += 1
                return ev.topic + "-docs"

            docs = effect.run_effect("search", search, tokens=12, cost_usd=0.12)
            budget.report_usage(tokens=12, cost_usd=0.12)
            return DocsEvent(docs=docs)

        @step
        @adapter.wrap_step(
            node_id="answer",
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=8,
            estimated_cost_usd=0.08,
            is_synthesis=True,
        )
        async def answer(self, ev: DocsEvent) -> StopEvent:
            calls["answer"] += 1
            effect = current_effect_guard()
            budget = current_budget_guard()
            assert effect is not None and budget is not None

            def write() -> str:
                calls["write"] += 1
                return ev.docs + "-done"

            final = effect.run_effect("s3.put", write, tokens=8, cost_usd=0.08)
            budget.report_usage(tokens=8, cost_usd=0.08)
            return StopEvent(result=final)

    async def run_flow() -> str:
        return await ReplayFlow(timeout=10).run(topic="battery")

    first = asyncio.run(run_flow())
    assert first == "battery-docs-done"
    assert calls == {"fetch": 1, "answer": 1, "search": 1, "write": 1}
    assert engine.budget is not None
    charged_tokens = engine.budget.committed_tokens()
    live_summary = engine.run_summary()

    engine.mode = ExecutionMode.REPLAY_EXACT
    second = asyncio.run(run_flow())
    assert second == first
    assert calls == {"fetch": 1, "answer": 1, "search": 1, "write": 1}
    assert engine.budget.committed_tokens() == charged_tokens
    replay_rows = [row for row in engine.telemetry() if row.execution_mode == "REPLAYED"]
    assert {row.node_id for row in replay_rows} == {"fetch", "answer"}
    assert all(row.tokens == 0 and row.cost_usd == 0.0 for row in replay_rows)
    stored = engine.storage.get_node_execution("li-replay", "answer")
    assert stored is not None
    assert stored.status is NodeStatus.REPLAYED
    assert stored.tokens == 8
    assert stored.cost_usd == 0.08

    delta = diff_runs(live_summary, engine.run_summary())
    assert delta.replayed_nodes == ("answer", "fetch")
    assert delta.side_effects_skipped == 2
    assert delta.tokens_charged_delta == 0
    assert delta.tokens_saved == 20
