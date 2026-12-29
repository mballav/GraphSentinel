"""LangGraph and LlamaIndex adapters replay a branching graph."""

import asyncio

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from graphsentinel import (
    BudgetPolicy,
    BudgetTracker,
    ExecutionMode,
    InMemoryStorage,
    NodeStatus,
    SentinelEngine,
    current_budget_guard,
)
from graphsentinel.adapters.langgraph import LangGraphAdapter
from graphsentinel.adapters.llamaindex import LlamaIndexAdapter


class _State(TypedDict, total=False):
    question: str
    docs: str
    explanation: str
    quote: str
    final: str


def test_langgraph_replays_unchanged_nodes_and_reexecutes_invalidated_subgraph() -> None:
    calls: list[str] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="lg-1",
        graph_id="support",
        mode=ExecutionMode.LIVE,
        config_version="v1",
    )
    adapter = LangGraphAdapter(engine)

    def fetch(state: _State) -> dict[str, str]:
        calls.append("fetch")
        return {"docs": state["question"] + "-docs"}

    def explain(state: _State) -> dict[str, str]:
        calls.append("explain")
        return {"explanation": state["docs"] + "-why"}

    def quote(state: _State) -> dict[str, str]:
        calls.append("quote")
        return {"quote": state["docs"] + "-q"}

    def finalize(state: _State) -> dict[str, str]:
        calls.append("finalize")
        return {"final": state["explanation"] + "-done"}

    graph = StateGraph(_State)
    graph.add_node("fetch", adapter.wrap_node("fetch", fetch, reads=("question",)))
    graph.add_node(
        "explain",
        adapter.wrap_node("explain", explain, upstream_ids=("fetch",), reads=("docs",)),
    )
    graph.add_node(
        "quote",
        adapter.wrap_node("quote", quote, upstream_ids=("fetch",), reads=("docs",)),
    )
    graph.add_node(
        "finalize",
        adapter.wrap_node(
            "finalize",
            finalize,
            upstream_ids=("explain",),
            reads=("explanation",),
        ),
    )
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "explain")
    graph.add_edge("fetch", "quote")
    graph.add_edge("explain", "finalize")
    graph.add_edge("quote", END)
    graph.add_edge("finalize", END)
    app = graph.compile()

    first = app.invoke({"question": "battery"})
    assert set(calls) == {"fetch", "explain", "quote", "finalize"}
    assert first["final"] == "battery-docs-why-done"
    assert first["quote"] == "battery-docs-q"

    calls.clear()
    engine.mode = ExecutionMode.REPLAY_EXACT
    second = app.invoke({"question": "battery"})
    assert calls == []
    assert second["final"] == first["final"]
    assert second["quote"] == first["quote"]

    calls.clear()
    engine.mode = ExecutionMode.PARTIAL_REEXEC
    assert engine.invalidate("explain") == frozenset({"explain", "finalize"})
    third = app.invoke({"question": "battery"})
    assert set(calls) == {"explain", "finalize"}
    assert third["quote"] == first["quote"]
    assert third["final"] == first["final"]


def test_llamaindex_replays_unchanged_nodes_and_reexecutes_invalidated_subgraph() -> None:
    calls: list[str] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="li-1",
        graph_id="support",
        mode=ExecutionMode.LIVE,
        config_version="v1",
    )
    adapter = LlamaIndexAdapter(engine)

    class DocsEvent(Event):
        docs: str

    class ExplanationEvent(Event):
        explanation: str

    class QuoteEvent(Event):
        quote: str

    class FinalEvent(Event):
        final: str

    class SupportFlow(Workflow):
        @step
        @adapter.wrap_step(node_id="fetch", reads=("topic",))
        async def fetch(self, ev: StartEvent) -> DocsEvent:
            calls.append("fetch")
            return DocsEvent(docs=ev.topic + "-docs")

        @step
        @adapter.wrap_step(node_id="explain", upstream_ids=("fetch",), reads=("docs",))
        async def explain(self, ev: DocsEvent) -> ExplanationEvent:
            calls.append("explain")
            return ExplanationEvent(explanation=ev.docs + "-why")

        @step
        @adapter.wrap_step(node_id="quote", upstream_ids=("fetch",), reads=("docs",))
        async def quote(self, ev: DocsEvent) -> QuoteEvent:
            calls.append("quote")
            return QuoteEvent(quote=ev.docs + "-q")

        @step
        @adapter.wrap_step(
            node_id="finalize",
            upstream_ids=("explain",),
            reads=("explanation",),
        )
        async def finalize(self, ev: ExplanationEvent) -> FinalEvent:
            calls.append("finalize")
            return FinalEvent(final=ev.explanation + "-done")

        @step
        @adapter.wrap_step(node_id="join", upstream_ids=("finalize", "quote"))
        async def join(self, final: FinalEvent, quote: QuoteEvent) -> StopEvent:
            calls.append("join")
            return StopEvent(result={"final": final.final, "quote": quote.quote})

    async def run_flow() -> dict[str, str]:
        return await SupportFlow(timeout=10).run(topic="battery")

    first = asyncio.run(run_flow())
    assert set(calls) == {"fetch", "explain", "quote", "finalize", "join"}
    assert first == {"final": "battery-docs-why-done", "quote": "battery-docs-q"}

    calls.clear()
    engine.mode = ExecutionMode.REPLAY_EXACT
    second = asyncio.run(run_flow())
    assert calls == []
    assert second == first

    calls.clear()
    engine.mode = ExecutionMode.PARTIAL_REEXEC
    dirty = engine.invalidate("explain")
    assert dirty == frozenset({"explain", "finalize", "join"})
    third = asyncio.run(run_flow())
    assert set(calls) == {"explain", "finalize", "join"}
    assert third == first


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _tight_policy(**overrides: object) -> BudgetPolicy:
    values: dict[str, object] = {
        "max_tokens": 100,
        "max_cost_usd": 10.0,
        "max_latency_ms": 1000,
        "synthesis_reserve_tokens": 40,
        "synthesis_reserve_cost": 1.0,
        "degrade_at_ratio": 0.8,
        "allow_partial": False,
    }
    values.update(overrides)
    return BudgetPolicy(**values)  # type: ignore[arg-type]


def test_langgraph_prunes_skippable_branch_and_protects_synthesis() -> None:
    calls: list[str] = []
    seen_top_k: list[int] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="lg-budget",
        graph_id="support",
        budget_policy=_tight_policy(),
    )
    adapter = LangGraphAdapter(engine)

    def fetch(state: _State) -> dict[str, str]:
        calls.append("fetch")
        guard = current_budget_guard()
        assert guard is not None
        guard.report_usage(tokens=50, cost_usd=0.5)
        return {"docs": state["question"] + "-docs"}

    def quote(state: _State) -> dict[str, str]:
        calls.append("quote")
        return {"quote": state["docs"] + "-q"}

    def synthesize(state: _State) -> dict[str, str]:
        calls.append("synthesize")
        guard = current_budget_guard()
        assert guard is not None
        seen_top_k.append(guard.scale(8))
        guard.report_usage(tokens=30, cost_usd=0.3)
        return {"final": state["docs"] + "-answer"}

    graph = StateGraph(_State)
    graph.add_node(
        "fetch",
        adapter.wrap_node(
            "fetch",
            fetch,
            reads=("question",),
            estimated_tokens=50,
            estimated_cost_usd=0.5,
        ),
    )
    graph.add_node(
        "quote",
        adapter.wrap_node(
            "quote",
            quote,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=30,
            estimated_cost_usd=0.3,
            skippable=True,
            fallback={"quote": ""},
        ),
    )
    graph.add_node(
        "synthesize",
        adapter.wrap_node(
            "synthesize",
            synthesize,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=30,
            estimated_cost_usd=0.3,
            is_synthesis=True,
        ),
    )
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "quote")
    graph.add_edge("fetch", "synthesize")
    graph.add_edge("quote", END)
    graph.add_edge("synthesize", END)
    result = graph.compile().invoke({"question": "battery"})

    assert calls == ["fetch", "synthesize"] or set(calls) == {"fetch", "synthesize"}
    assert "quote" not in calls
    assert result["quote"] == ""
    assert result["final"] == "battery-docs-answer"
    assert engine.partial
    assert engine.storage.get_run("lg-budget").metadata["status"] == "PARTIAL"  # type: ignore[union-attr]
    assert engine.storage.get_node_execution("lg-budget", "quote").status is NodeStatus.PRUNED  # type: ignore[union-attr]
    assert seen_top_k == [8]


def test_langgraph_degrades_retrieval_when_budget_is_tight() -> None:
    seen: list[int] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="lg-degrade",
        graph_id="support",
        budget_policy=_tight_policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0),
    )
    adapter = LangGraphAdapter(engine)

    def fetch(state: _State) -> dict[str, str]:
        guard = current_budget_guard()
        assert guard is not None
        guard.report_usage(tokens=80, cost_usd=0.2)
        return {"docs": state["question"]}

    def retrieve(state: _State) -> dict[str, str]:
        guard = current_budget_guard()
        assert guard is not None
        seen.append(guard.degrade_level)
        seen.append(guard.scale(8))
        guard.report_usage(tokens=5, cost_usd=0.05)
        return {"quote": state["docs"]}

    graph = StateGraph(_State)
    graph.add_node(
        "fetch",
        adapter.wrap_node(
            "fetch",
            fetch,
            reads=("question",),
            estimated_tokens=80,
            estimated_cost_usd=0.2,
        ),
    )
    graph.add_node(
        "retrieve",
        adapter.wrap_node(
            "retrieve",
            retrieve,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=5,
            estimated_cost_usd=0.05,
        ),
    )
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "retrieve")
    graph.add_edge("retrieve", END)
    graph.compile().invoke({"question": "battery"})
    assert seen == [1, 4]


def test_langgraph_latency_budget_prunes_branch_and_keeps_synthesis() -> None:
    clock = _Clock()
    calls: list[str] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="lg-latency",
        graph_id="support",
        budget=BudgetTracker(_tight_policy(max_latency_ms=100), clock=clock),
    )
    adapter = LangGraphAdapter(engine)

    def fetch(state: _State) -> dict[str, str]:
        calls.append("fetch")
        clock.now = 0.2
        guard = current_budget_guard()
        assert guard is not None
        guard.report_usage(tokens=10, cost_usd=0.1)
        return {"docs": state["question"]}

    def quote(state: _State) -> dict[str, str]:
        calls.append("quote")
        return {"quote": "q"}

    def synthesize(state: _State) -> dict[str, str]:
        calls.append("synthesize")
        guard = current_budget_guard()
        assert guard is not None
        assert guard.degrade_level == 2
        guard.report_usage(tokens=10, cost_usd=0.1)
        return {"final": state["docs"] + "-answer"}

    graph = StateGraph(_State)
    graph.add_node(
        "fetch",
        adapter.wrap_node(
            "fetch", fetch, reads=("question",), estimated_tokens=10, estimated_cost_usd=0.1
        ),
    )
    graph.add_node(
        "quote",
        adapter.wrap_node(
            "quote",
            quote,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=10,
            estimated_cost_usd=0.1,
            skippable=True,
            fallback={"quote": ""},
        ),
    )
    graph.add_node(
        "synthesize",
        adapter.wrap_node(
            "synthesize",
            synthesize,
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=10,
            estimated_cost_usd=0.1,
            is_synthesis=True,
        ),
    )
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "quote")
    graph.add_edge("fetch", "synthesize")
    graph.add_edge("quote", END)
    graph.add_edge("synthesize", END)
    result = graph.compile().invoke({"question": "battery"})
    assert "quote" not in calls
    assert "synthesize" in calls
    assert result["final"] == "battery-answer"
    assert result["quote"] == ""
    assert engine.partial


def test_llamaindex_prunes_skippable_branch_and_protects_synthesis() -> None:
    calls: list[str] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="li-budget",
        graph_id="support",
        budget_policy=_tight_policy(),
    )
    adapter = LlamaIndexAdapter(engine)

    class DocsEvent(Event):
        docs: str

    class QuoteEvent(Event):
        quote: str

    class AnswerEvent(Event):
        answer: str

    class BudgetFlow(Workflow):
        @step
        @adapter.wrap_step(
            node_id="fetch",
            reads=("topic",),
            estimated_tokens=50,
            estimated_cost_usd=0.5,
        )
        async def fetch(self, ev: StartEvent) -> DocsEvent:
            calls.append("fetch")
            guard = current_budget_guard()
            assert guard is not None
            guard.report_usage(tokens=50, cost_usd=0.5)
            return DocsEvent(docs=ev.topic + "-docs")

        @step
        @adapter.wrap_step(
            node_id="quote",
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=30,
            estimated_cost_usd=0.3,
            skippable=True,
            bypass=QuoteEvent(quote=""),
        )
        async def quote(self, ev: DocsEvent) -> QuoteEvent:
            calls.append("quote")
            return QuoteEvent(quote=ev.docs + "-q")

        @step
        @adapter.wrap_step(
            node_id="synthesize",
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=30,
            estimated_cost_usd=0.3,
            is_synthesis=True,
        )
        async def synthesize(self, ev: DocsEvent) -> AnswerEvent:
            calls.append("synthesize")
            guard = current_budget_guard()
            assert guard is not None
            guard.report_usage(tokens=30, cost_usd=0.3)
            return AnswerEvent(answer=ev.docs + "-answer")

        @step
        @adapter.wrap_step(
            node_id="join",
            upstream_ids=("synthesize", "quote"),
            estimated_tokens=1,
            estimated_cost_usd=0.01,
            is_synthesis=True,
        )
        async def join(self, answer: AnswerEvent, quote: QuoteEvent) -> StopEvent:
            calls.append("join")
            guard = current_budget_guard()
            assert guard is not None
            guard.report_usage(tokens=1, cost_usd=0.01)
            return StopEvent(result={"answer": answer.answer, "quote": quote.quote})

    async def run_flow() -> dict[str, str]:
        return await BudgetFlow(timeout=10).run(topic="battery")

    result = asyncio.run(run_flow())
    assert "quote" not in calls
    assert "synthesize" in calls
    assert "join" in calls
    assert result == {"answer": "battery-docs-answer", "quote": ""}
    assert engine.partial
    pruned = engine.storage.get_node_execution("li-budget", "quote")
    assert pruned is not None
    assert pruned.status is NodeStatus.PRUNED


def test_llamaindex_latency_budget_prunes_branch_and_keeps_synthesis() -> None:
    clock = _Clock()
    calls: list[str] = []
    engine = SentinelEngine(
        InMemoryStorage(),
        run_id="li-latency",
        graph_id="support",
        budget=BudgetTracker(_tight_policy(max_latency_ms=100), clock=clock),
    )
    adapter = LlamaIndexAdapter(engine)

    class DocsEvent(Event):
        docs: str

    class QuoteEvent(Event):
        quote: str

    class AnswerEvent(Event):
        answer: str

    class LatencyFlow(Workflow):
        @step
        @adapter.wrap_step(
            node_id="fetch",
            reads=("topic",),
            estimated_tokens=10,
            estimated_cost_usd=0.1,
        )
        async def fetch(self, ev: StartEvent) -> DocsEvent:
            calls.append("fetch")
            clock.now = 0.2
            guard = current_budget_guard()
            assert guard is not None
            guard.report_usage(tokens=10, cost_usd=0.1)
            return DocsEvent(docs=ev.topic)

        @step
        @adapter.wrap_step(
            node_id="quote",
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=10,
            estimated_cost_usd=0.1,
            skippable=True,
            bypass=QuoteEvent(quote=""),
        )
        async def quote(self, ev: DocsEvent) -> QuoteEvent:
            calls.append("quote")
            return QuoteEvent(quote="q")

        @step
        @adapter.wrap_step(
            node_id="synthesize",
            upstream_ids=("fetch",),
            reads=("docs",),
            estimated_tokens=10,
            estimated_cost_usd=0.1,
            is_synthesis=True,
        )
        async def synthesize(self, ev: DocsEvent) -> AnswerEvent:
            calls.append("synthesize")
            guard = current_budget_guard()
            assert guard is not None
            assert guard.degrade_level == 2
            guard.report_usage(tokens=10, cost_usd=0.1)
            return AnswerEvent(answer=ev.docs + "-answer")

        @step
        @adapter.wrap_step(
            node_id="join",
            upstream_ids=("synthesize", "quote"),
            estimated_tokens=1,
            estimated_cost_usd=0.01,
            is_synthesis=True,
        )
        async def join(self, answer: AnswerEvent, quote: QuoteEvent) -> StopEvent:
            calls.append("join")
            guard = current_budget_guard()
            assert guard is not None
            guard.report_usage(tokens=1, cost_usd=0.01)
            return StopEvent(result={"answer": answer.answer, "quote": quote.quote})

    async def run_flow() -> dict[str, str]:
        return await LatencyFlow(timeout=10).run(topic="battery")

    result = asyncio.run(run_flow())
    assert "quote" not in calls
    assert "synthesize" in calls
    assert result == {"answer": "battery-answer", "quote": ""}
    assert engine.partial
