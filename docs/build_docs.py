"""Generate the static GraphSentinel documentation site."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent

PAGES: list[tuple[str, str, str]] = []


def page(path: str, title: str, body: str) -> None:
    PAGES.append((path, title, body))


def html_page(path: str, title: str, body: str) -> str:
    depth = path.count("/")
    root = "." if depth == 0 else "/".join([".."] * depth)
    css = f"{root}/css/docs.css"
    nav = f"{root}/js/nav.js"
    docs = f"{root}/js/docs.js"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} · GraphSentinel</title>
  <link rel="stylesheet" href="{css}">
  <script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
</head>
<body data-root="{root}" data-page="{path}">
  <div class="layout">
    <nav class="sidebar" id="sidebar" aria-label="Documentation"></nav>
    <main class="content">
      <article class="paper">
        {body}
        <div class="pager" id="pager"></div>
      </article>
    </main>
  </div>
  <script src="{nav}"></script>
  <script src="{docs}"></script>
</body>
</html>
"""


page(
    "index.html",
    "Overview",
    """
<h1>GraphSentinel documentation</h1>
<p class="lede">GraphSentinel is a framework-neutral runtime add-on for GenAI graph execution. It memoizes node outputs, invalidates the downstream cone when inputs change, can enforce a run-wide token, cost, and latency budget, and reuses committed side-effect receipts on retry or re-execution.</p>
<div class="cards">
  <a class="card" href="getting-started/introduction.html"><strong>Introduction</strong>A plain-language tour of what GraphSentinel is.</a>
  <a class="card" href="getting-started/installation.html"><strong>Installation</strong>Install the core package and optional extras.</a>
  <a class="card" href="getting-started/quick-start.html"><strong>Quick start</strong>Wrap a small graph and replay unchanged nodes.</a>
  <a class="card" href="articles/how-graphsentinel-works.html"><strong>How it works</strong>The full visit, hash, replay, and budget path.</a>
</div>
<h2>What you can configure</h2>
<ul>
  <li>Storage backend: in-memory or PostgreSQL</li>
  <li>Run identity: <code>run_id</code>, <code>graph_id</code>, <code>config_version</code>, <code>context_pins</code></li>
  <li>Execution mode: <code>LIVE</code>, <code>REPLAY_EXACT</code>, <code>PARTIAL_REEXEC</code></li>
  <li>Per-node slice, parents, estimates, synthesis, skippable, fallback or bypass</li>
  <li>Budget policy: token, cost, latency, synthesis reserve, degradation ratio, partial runs</li>
  <li>Side effects: <code>replay_scope</code>, shared <code>SideEffectLedger</code>, <code>run_effect</code> keys</li>
</ul>
<p>The left sidebar lists every topic. Each item is a link. Start with the <a href="getting-started/introduction.html">Introduction</a> if you want a plain-language tour first.</p>
""",
)

page(
    "getting-started/introduction.html",
    "Introduction",
    """
<h1>Introduction</h1>
<p class="lede">GraphSentinel helps a GenAI graph avoid repeating work it has already done, and helps a run stay inside a spending and time limit.</p>
<p>A graph is a set of steps. One step might fetch documents. Another might write an answer. Each step reads some inputs and produces an output. Those steps can be expensive: they may call a model, search a store, or wait on a tool.</p>
<p>GraphSentinel sits beside that graph. It does not replace LangGraph or LlamaIndex. Your graph still decides which step runs next. GraphSentinel watches each step and answers a simple question: can we reuse the last result, or do we need to run this step again?</p>
<h2>The idea in one pass</h2>
<ol>
  <li>A step is about to run.</li>
  <li>GraphSentinel looks at the inputs that step actually uses, plus a few identity values such as the prompt version.</li>
  <li>If those inputs match a stored result, the stored result is returned and the step is skipped.</li>
  <li>If the inputs changed, the step runs again. Steps that depend on it are marked so they will not reuse stale results.</li>
  <li>If you turned on a budget, GraphSentinel also checks whether the run still has enough tokens, money, and time for this step.</li>
</ol>
<h2>What GraphSentinel is and what it is not</h2>
<h3>What GraphSentinel is</h3>
<ul>
  <li>A helper library that wraps graph steps and remembers their outputs.</li>
  <li>A cache keyed by the step's real inputs, so an unchanged step can be replayed.</li>
  <li>A change tracker: when one step's inputs change, the steps that depend on it are marked dirty and recomputed.</li>
  <li>An optional budget guard for one run. It can let a step run normally, ask the step to do less work, or skip an optional step.</li>
  <li>A side-effect guard. External calls wrapped with <code>run_effect</code> reuse a committed receipt on retry or re-execution.</li>
  <li>A small adapter layer for LangGraph and LlamaIndex, plus a core engine you can call yourself.</li>
  <li>A storage layer that can keep results in memory or in PostgreSQL.</li>
</ul>
<h3>What GraphSentinel is not</h3>
<ul>
  <li>It is not a graph framework. It does not draw the graph, choose the next step, or replace LangGraph or LlamaIndex.</li>
  <li>It is not a language model, a retriever, or a prompt library. Your steps still do that work.</li>
  <li>It is not an automatic meter. LangGraph and LlamaIndex do not tell it how many tokens a step will use. You supply estimates when you wrap a step.</li>
  <li>It is not a full monitoring or billing product. It keeps a run ledger for admission decisions, not a company-wide cost report.</li>
  <li>It does not shrink a step by itself. When the budget is tight, the step must read the budget guard and choose smaller settings, such as a lower <code>top_k</code>.</li>
  <li>It does not cancel the rest of the graph when one step is skipped. Later steps are still visited and decided one by one.</li>
  <li>It does not intercept external calls by itself. A step must wrap API calls, writes, and tools with <code>run_effect</code> or those calls can still repeat.</li>
</ul>
<h2>A small picture</h2>
<p>Imagine a support graph with three steps: fetch documents, collect a quote, and write the answer. On the first run every step executes and GraphSentinel stores the results. On the second run, if the question and settings are the same, the stored results come back and the expensive steps do not run again. If only the answer prompt changed, fetch and quote can still be reused, and the answer step runs again.</p>
<h2>Where to go next</h2>
<ul>
  <li><a href="installation.html">Installation</a> — install the package and optional extras.</li>
  <li><a href="quick-start.html">Quick start</a> — run a tiny graph and see replay.</li>
  <li><a href="../articles/how-graphsentinel-works.html">How GraphSentinel works</a> — the same story with more detail.</li>
</ul>
""",
)

page(
    "getting-started/installation.html",
    "Installation",
    """
<h1>Installation</h1>
<p class="lede">GraphSentinel requires Python 3.10 or newer. The core package has no runtime dependencies.</p>
<h2>From a checkout</h2>
<pre><code>pip install -e .
pip install -e ".[dev]"
pip install -e ".[dev,postgres]"
pip install -e ".[dev,frameworks]"</code></pre>
<h2>Optional extras</h2>
<table>
  <thead><tr><th>Extra</th><th>Installs</th><th>When you need it</th></tr></thead>
  <tbody>
    <tr><td><code>postgres</code></td><td><code>psycopg[binary]&gt;=3.2</code></td><td>Persist runs and artifacts in PostgreSQL</td></tr>
    <tr><td><code>frameworks</code></td><td><code>langgraph==1.2.25</code>, <code>llama-index-core==0.14.25</code></td><td>Use the LangGraph or LlamaIndex adapters</td></tr>
    <tr><td><code>dev</code></td><td><code>pytest&gt;=8.0</code></td><td>Run the test suite</td></tr>
  </tbody>
</table>
<h2>Imports</h2>
<pre><code>from graphsentinel import SentinelEngine, InMemoryStorage, BudgetPolicy
from graphsentinel.adapters.langgraph import LangGraphAdapter
from graphsentinel.adapters.llamaindex import LlamaIndexAdapter</code></pre>
<p>The top-level <code>graphsentinel</code> package does not import LangGraph or LlamaIndex. Import adapters from their modules.</p>
<h2>PostgreSQL driver</h2>
<p>If you construct <code>PostgresStorage</code> without installing psycopg, <code>PostgresStorage.connect</code> raises <code>ImportError</code> and tells you to install <code>graphsentinel[postgres]</code>.</p>
<h2>Verify</h2>
<pre><code>pytest</code></pre>
<p>The PostgreSQL behavioral test runs when <code>GRAPH_SENTINEL_POSTGRES_DSN</code> is set. SQL shape tests run without a database.</p>
""",
)

page(
    "getting-started/quick-start.html",
    "Quick start",
    """
<h1>Quick start</h1>
<p class="lede">This tutorial runs a two-node graph twice. The second run replays both nodes from storage.</p>
<h2>1. Create an engine</h2>
<pre><code>from graphsentinel import InMemoryStorage, SentinelEngine

storage = InMemoryStorage()
engine = SentinelEngine(
    storage,
    run_id="demo-1",
    graph_id="support",
    config_version="v1",
)</code></pre>
<h2>2. Drive nodes through the engine</h2>
<pre><code>from graphsentinel import StepAction

def run_fetch(question: str) -&gt; str:
    decision = engine.before_step("fetch", {"question": question})
    if decision.action == StepAction.REPLAY_HIT:
        return decision.cached_output["docs"]
    docs = question + "-docs"
    engine.after_step("fetch", {"docs": docs})
    return docs

def run_answer(docs: str) -&gt; str:
    decision = engine.before_step(
        "answer",
        {"docs": docs},
        upstream_ids=("fetch",),
    )
    if decision.action == StepAction.REPLAY_HIT:
        return decision.cached_output["answer"]
    answer = docs + "-ok"
    engine.after_step("answer", {"answer": answer})
    return answer

print(run_answer(run_fetch("battery")))</code></pre>
<h2>3. Replay the same inputs</h2>
<p>Call the same functions again with <code>question="battery"</code>. Both <code>before_step</code> calls return <code>REPLAY_HIT</code>. Change the question and the hashes miss, so the nodes execute again.</p>
<h2>4. Move to a framework adapter</h2>
<p>In a real graph, wrap nodes instead of calling the engine by hand. Continue with the <a href="../tutorials/langgraph.html">LangGraph tutorial</a> or the <a href="../tutorials/llamaindex.html">LlamaIndex tutorial</a>.</p>
<div class="note">A cache key is the hash of <code>node_id</code>, the selected input slice, <code>config_version</code>, and <code>context_pins</code>. Change any of those and the node re-executes.</div>
""",
)

page(
    "tutorials/langgraph.html",
    "LangGraph graphs",
    """
<h1>LangGraph graphs</h1>
<p class="lede">Wrap each StateGraph node. The adapter reads named channels, asks the engine, and either returns a cached delta, runs the node, or returns a fallback.</p>
<pre><code>from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph

from graphsentinel import InMemoryStorage, SentinelEngine
from graphsentinel.adapters.langgraph import LangGraphAdapter

class State(TypedDict, total=False):
    question: str
    docs: str
    final: str

engine = SentinelEngine(InMemoryStorage(), run_id="lg-demo", graph_id="support")
adapter = LangGraphAdapter(engine)

def fetch(state: State) -&gt; dict[str, str]:
    return {"docs": state["question"] + "-docs"}

def answer(state: State) -&gt; dict[str, str]:
    return {"final": state["docs"] + "-ok"}

graph = StateGraph(State)
graph.add_node("fetch", adapter.wrap_node("fetch", fetch, reads=("question",)))
graph.add_node(
    "answer",
    adapter.wrap_node(
        "answer",
        answer,
        upstream_ids=("fetch",),
        reads=("docs",),
    ),
)
graph.add_edge(START, "fetch")
graph.add_edge("fetch", "answer")
graph.add_edge("answer", END)
app = graph.compile()
print(app.invoke({"question": "battery"}))</code></pre>
<h2>What to pass to wrap_node</h2>
<table>
  <thead><tr><th>Argument</th><th>Purpose</th></tr></thead>
  <tbody>
    <tr><td><code>reads</code></td><td>Channels included in the input hash. Empty means the whole state.</td></tr>
    <tr><td><code>upstream_ids</code></td><td>Parents recorded for invalidation.</td></tr>
    <tr><td><code>estimated_tokens</code>, <code>estimated_cost_usd</code></td><td>Required when the engine has a budget.</td></tr>
    <tr><td><code>is_synthesis</code></td><td>Lets the node spend the synthesis reserve.</td></tr>
    <tr><td><code>skippable</code></td><td>Allows the budget to drop this node.</td></tr>
    <tr><td><code>fallback</code></td><td>State delta returned on prune. Default is <code>{}</code>.</td></tr>
  </tbody>
</table>
<p>Sync and async node functions are both supported. If the node accepts a second argument, the wrapper forwards LangGraph <code>config</code>.</p>
""",
)

page(
    "tutorials/llamaindex.html",
    "LlamaIndex workflows",
    """
<h1>LlamaIndex workflows</h1>
<p class="lede">Place <code>wrap_step</code> under <code>@step</code> so the workflow still sees the original event annotations.</p>
<pre><code>from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from graphsentinel import InMemoryStorage, SentinelEngine
from graphsentinel.adapters.llamaindex import LlamaIndexAdapter

engine = SentinelEngine(InMemoryStorage(), run_id="li-demo", graph_id="support")
adapter = LlamaIndexAdapter(engine)

class DocsEvent(Event):
    docs: str

class DemoFlow(Workflow):
    @step
    @adapter.wrap_step(node_id="fetch", reads=("topic",))
    async def fetch(self, ev: StartEvent) -&gt; DocsEvent:
        return DocsEvent(docs=ev.topic + "-docs")

    @step
    @adapter.wrap_step(node_id="answer", upstream_ids=("fetch",), reads=("docs",))
    async def answer(self, ev: DocsEvent) -&gt; StopEvent:
        return StopEvent(result=ev.docs + "-ok")</code></pre>
<h2>Replay and prune</h2>
<p>On a cache hit the adapter rebuilds the original event class from the stored payload, so routing stays the same. Steps must return an <code>Event</code>.</p>
<p>If a step can be pruned, pass <code>bypass=...</code> with an event of the type the step normally returns. A prune without <code>bypass</code> raises <code>TypeError</code>.</p>
<pre><code>@adapter.wrap_step(
    node_id="quote",
    upstream_ids=("fetch",),
    reads=("docs",),
    estimated_tokens=400,
    estimated_cost_usd=0.02,
    skippable=True,
    bypass=QuoteEvent(quote=""),
)</code></pre>
""",
)

page(
    "tutorials/core-engine.html",
    "Using the engine directly",
    """
<h1>Using the engine directly</h1>
<p class="lede">Adapters are optional. Any host can call <code>before_step</code> and <code>after_step</code>.</p>
<pre><code>decision = engine.before_step(
    "retrieve",
    {"query": query},
    upstream_ids=(),
    estimated_tokens=800,
    estimated_cost_usd=0.04,
    skippable=False,
)
if decision.action == StepAction.REPLAY_HIT:
    docs = decision.cached_output
elif decision.action == StepAction.PRUNE_SKIP:
    docs = {"docs": []}
else:
    docs = retrieve(query)
    engine.after_step("retrieve", docs)</code></pre>
<h2>Per-visit overrides</h2>
<p><code>before_step</code> accepts <code>config_version</code> and <code>context_pins</code> for that visit. Pins are merged on top of the engine pins. <code>graph_id</code> is always pinned.</p>
<h2>Inspect a run</h2>
<pre><code>engine.storage.get_run(engine.run_id)
engine.storage.list_node_executions(engine.run_id)
engine.invalidation_set()
engine.partial
engine.effects.audit_log()</code></pre>
<p>If the node raises, call <code>engine.fail_step(node_id)</code> before retrying. Adapters do this automatically.</p>
""",
)

page(
    "tutorials/storage.html",
    "Storage configuration",
    """
<h1>Storage configuration</h1>
<p class="lede">Every engine needs a storage backend. Artifacts are global and keyed by input hash. Run rows and node execution rows are scoped to <code>run_id</code>.</p>
<h2>In-memory storage</h2>
<pre><code>from graphsentinel import InMemoryStorage, SentinelEngine

storage = InMemoryStorage()
engine = SentinelEngine(storage, run_id="run-1", graph_id="support")</code></pre>
<p><code>InMemoryStorage</code> takes no constructor arguments. It is process-local. Use it for tests and single-process runs. Reads return copies with mapping key types restored.</p>
<h2>PostgreSQL storage</h2>
<pre><code>pip install "graphsentinel[postgres]"</code></pre>
<pre><code>from graphsentinel import PostgresStorage, SentinelEngine

storage = PostgresStorage.connect("postgresql://user:pass@localhost:5432/graphsentinel")
try:
    engine = SentinelEngine(storage, run_id="run-1", graph_id="support")
    ...
finally:
    storage.close()</code></pre>
<p>Or use the context manager:</p>
<pre><code>with PostgresStorage.connect(dsn) as storage:
    engine = SentinelEngine(storage, run_id="run-1", graph_id="support")</code></pre>
<p><code>connect(dsn)</code> opens a psycopg connection, creates tables if needed, and returns the backend. You can also pass an existing connection to <code>PostgresStorage(connection)</code> and call <code>ensure_schema()</code> yourself.</p>
<div class="warn">Pass a dedicated connection. Each public method commits on success and rolls back on failure. Do not share that connection with unrelated transactions.</div>
<h2>Schema created by ensure_schema</h2>
<ul>
  <li><code>graphsentinel_runs</code> — <code>run_id</code>, <code>graph_id</code>, <code>created_at</code>, <code>metadata</code></li>
  <li><code>graphsentinel_node_executions</code> — one row per <code>(run_id, node_id)</code></li>
  <li><code>graphsentinel_artifacts</code> — payload keyed by <code>input_hash</code></li>
</ul>
<h2>Share storage across runs</h2>
<p>Reuse one backend for many engines. A later run with the same input hash can replay an artifact written by an earlier run. Use a new <code>run_id</code> for each engine instance.</p>
<h2>Delete a cached artifact</h2>
<pre><code>storage.delete_artifact(input_hash)</code></pre>
<p>Missing keys are a no-op. The next visit with that hash becomes a cache miss.</p>
<h2>Test DSN</h2>
<p>Set <code>GRAPH_SENTINEL_POSTGRES_DSN</code> to exercise the live PostgreSQL test.</p>
""",
)

page(
    "tutorials/budgeting.html",
    "Budgeting a run",
    """
<h1>Budgeting a run</h1>
<p class="lede">Attach a policy to the engine, then give every wrapped node a token and cost estimate. LangGraph and LlamaIndex do not predict usage for you.</p>
<pre><code>from graphsentinel import BudgetPolicy, InMemoryStorage, SentinelEngine, current_budget_guard

engine = SentinelEngine(
    InMemoryStorage(),
    run_id="budget-1",
    graph_id="support",
    budget_policy=BudgetPolicy(
        max_tokens=8000,
        max_cost_usd=0.50,
        max_latency_ms=15000,
        synthesis_reserve_tokens=1500,
        synthesis_reserve_cost=0.10,
        degrade_at_ratio=0.8,
        allow_partial=True,
    ),
)</code></pre>
<h2>Mark optional and synthesis nodes</h2>
<pre><code>adapter.wrap_node(
    "quote", quote,
    reads=("docs",),
    estimated_tokens=400,
    estimated_cost_usd=0.02,
    skippable=True,
    fallback={"quote": ""},
)

adapter.wrap_node(
    "answer", answer,
    reads=("docs",),
    estimated_tokens=1200,
    estimated_cost_usd=0.08,
    is_synthesis=True,
)</code></pre>
<p>Leave synthesis nodes at the default <code>skippable=False</code>. The tracker checks <code>skippable</code> first.</p>
<h2>Let the node degrade itself</h2>
<pre><code>def retrieve(state):
    guard = current_budget_guard()
    top_k = 8
    if guard is not None:
        top_k = guard.scale(8)
        docs = search(state["question"], top_k=top_k)
        guard.report_usage(tokens=320, cost_usd=0.018)
        return {"docs": docs}
    return {"docs": search(state["question"], top_k=top_k)}</code></pre>
<p><code>scale</code> keeps the value at level 0, halves it at level 1, and quarters it at level 2, never below 1. If the node ignores the guard, it still runs at full size.</p>
<h2>Read the outcome</h2>
<pre><code>engine.partial
engine.storage.get_run(engine.run_id).metadata["status"]  # OK or PARTIAL</code></pre>
""",
)

page(
    "tutorials/side-effects.html",
    "Replay-safe side effects",
    """
<h1>Replay-safe side effects</h1>
<p class="lede">Wrap every external call the node makes. A committed receipt is reused on retry, partial re-execution, or a later engine that shares the same ledger scope.</p>
<pre><code>from graphsentinel import current_effect_guard

def publish(state):
    guard = current_effect_guard()
    receipt = guard.run_effect(
        "llm.complete",
        lambda: client.complete(state["prompt"]),
        tokens=400,
        cost_usd=0.02,
    )
    guard.report_usage(
        "llm.complete",
        tokens=receipt["usage"]["total_tokens"],
        cost_usd=receipt["usage"]["cost_usd"],
    )
    return {"text": receipt["text"]}</code></pre>
<h2>What the key means</h2>
<p>The ledger stores one receipt per <code>(replay_scope, node_id, input_hash, effect_key)</code>. <code>replay_scope</code> defaults to <code>run_id</code>. Pass the original run id as <code>replay_scope</code> and share the same <code>SideEffectLedger</code> when a later engine should reuse those receipts.</p>
<h2>Retries</h2>
<p>If the node raises after a write, the adapter calls <code>fail_step</code>. The reservation is released, committed receipts stay, and the retry returns those receipts instead of writing again. If <code>fn</code> itself raises, that effect is rolled back and the retry may run it.</p>
<h2>Budget and telemetry</h2>
<p>A cache hit does not reserve budget. Telemetry for that visit uses <code>execution_mode="REPLAYED"</code> and charges 0. The original execution record keeps the historical tokens, cost, and latency. Wrap-time estimates still admit the node. <code>run_effect</code> stores the call estimate. After the provider returns, <code>report_usage</code> stores the actual tokens and cost. GraphSentinel measures latency. Settlement prefers those actuals when the node reported them.</p>
<h2>Compare two runs</h2>
<pre><code>from graphsentinel import diff_runs

live = engine.run_summary()
engine.mode = "REPLAY_EXACT"
# invoke the graph again
print(diff_runs(live, engine.run_summary()))</code></pre>
""",
)

page(
    "tutorials/tuning.html",
    "Tuning every setting",
    """
<h1>Tuning every setting</h1>
<p class="lede">This page walks through every knob a user can set. The reference page <a href="../reference/configuration.html">All configuration</a> lists the same settings in tables.</p>
<h2>Engine identity</h2>
<ul>
  <li><code>run_id</code> — unique id for this execution. Reusing a run id overwrites that run's stored rows.</li>
  <li><code>graph_id</code> — always added to <code>context_pins</code>. Change it to keep two graphs from sharing hashes.</li>
  <li><code>config_version</code> — bump when a prompt, model, or tool config changes. Default is <code>""</code>.</li>
  <li><code>context_pins</code> — extra identity such as model name, template revision, or corpus version.</li>
</ul>
<h2>Execution mode</h2>
<p>Start in <code>LIVE</code>. Switch to <code>REPLAY_EXACT</code> to refuse live calls. Switch to <code>PARTIAL_REEXEC</code> after <code>invalidate</code> to recompute only the dirty cone.</p>
<pre><code>engine.mode = "PARTIAL_REEXEC"
engine.invalidate("explain")</code></pre>
<h2>Node slice and parents</h2>
<p><code>reads</code> decides what enters the hash. Too wide a slice causes extra misses. Too narrow a slice can replay stale work. <code>upstream_ids</code> must match the real parents or invalidation will miss the cone.</p>
<h2>Budget policy</h2>
<ul>
  <li>Raise <code>max_tokens</code>, <code>max_cost_usd</code>, or <code>max_latency_ms</code> to give the run more room.</li>
  <li>Set synthesis reserves so retrieval cannot consume the answer budget.</li>
  <li>Lower <code>degrade_at_ratio</code> to start shrinking work earlier. Default is <code>0.8</code>.</li>
  <li>Set <code>allow_partial=False</code> to prune a required node whose estimate does not fit.</li>
</ul>
<h2>Per-node budget flags</h2>
<ul>
  <li>Estimates must be positive. Missing estimates raise when a budget is configured.</li>
  <li><code>is_synthesis=True</code> on every node that must still finish the answer, including a join step.</li>
  <li><code>skippable=True</code> only on optional branches.</li>
  <li>LangGraph <code>fallback</code> and LlamaIndex <code>bypass</code> are the values later nodes see after a prune.</li>
</ul>
<h2>Storage</h2>
<p>Use <code>InMemoryStorage</code> while developing. Switch to <code>PostgresStorage.connect(dsn)</code> when artifacts must survive process restarts or be shared across workers. Keep one dedicated connection per <code>PostgresStorage</code> instance.</p>
<h2>Advanced engine hooks</h2>
<ul>
  <li><code>tracker=</code> reuse a <code>CausalGraphTracker</code> if you manage hashes yourself.</li>
  <li><code>clock=</code> inject a clock for tests. The engine clock stamps records. The budget tracker uses its own monotonic clock unless you pass <code>BudgetTracker(policy, clock=...)</code>.</li>
  <li><code>budget=</code> pass an existing tracker instead of <code>budget_policy</code>. Do not pass both.</li>
  <li><code>replay_scope=</code> ledger scope for side effects. Defaults to <code>run_id</code>. Reuse the original run id to share receipts across engines.</li>
  <li><code>effects=</code> pass an existing <code>SideEffectLedger</code> so retries and later engines see the same receipts.</li>
</ul>
""",
)

page(
    "tutorials/execution-modes.html",
    "Replay and re-execution",
    """
<h1>Replay and re-execution</h1>
<p class="lede">The engine mode decides what happens on a cache miss or a dirty node.</p>
<table>
  <thead><tr><th>Mode</th><th>Clean cache hit</th><th>Miss or dirty node</th></tr></thead>
  <tbody>
    <tr><td><code>LIVE</code></td><td>Replay</td><td>Execute, subject to budget</td></tr>
    <tr><td><code>REPLAY_EXACT</code></td><td>Replay</td><td>Raise <code>ReplayUnavailable</code></td></tr>
    <tr><td><code>PARTIAL_REEXEC</code></td><td>Replay</td><td>Execute only if dirty; otherwise raise</td></tr>
  </tbody>
</table>
<pre><code>from graphsentinel import ExecutionMode

engine.mode = ExecutionMode.REPLAY_EXACT
# second invoke should not call any node

engine.mode = ExecutionMode.PARTIAL_REEXEC
engine.invalidate("explain")
# only explain and its downstream nodes run</code></pre>
<div class="mermaid">
flowchart TD
    visit["before_step"] --> hit{"Clean cache hit?"}
    hit -->|yes| replay["REPLAY_HIT"]
    hit -->|no| mode{"Mode"}
    mode -->|LIVE| live["EXECUTE or PRUNE_SKIP"]
    mode -->|REPLAY_EXACT| fail["ReplayUnavailable"]
    mode -->|PARTIAL_REEXEC| dirty{"Node dirty?"}
    dirty -->|yes| live
    dirty -->|no| fail
</div>
""",
)

page(
    "tutorials/invalidation.html",
    "Invalidating a subgraph",
    """
<h1>Invalidating a subgraph</h1>
<p class="lede">A dirty node cannot replay, even if an old artifact still exists for its previous hash.</p>
<h2>Automatic invalidation</h2>
<p>The first hash seen for a node in a run is the baseline. A later different hash marks that node and every recorded downstream node dirty.</p>
<h2>Explicit invalidation</h2>
<pre><code>dirty = engine.invalidate("explain")
# frozenset({"explain", "finalize"}) when finalize depends on explain</code></pre>
<p>Use this when something outside the hashed slice changed, such as a tool index the hash cannot see.</p>
<h2>Partial re-execution</h2>
<pre><code>engine.mode = "PARTIAL_REEXEC"
engine.invalidate("explain")
app.invoke(state)</code></pre>
<p>Clean siblings still replay. After a dirty node executes, <code>after_step</code> clears only that node's dirty bit. If that node wraps writes with <code>run_effect</code>, a committed receipt for the same input hash is reused instead of repeating the write.</p>
<div class="mermaid">
flowchart TD
    change["Hash change or invalidate"] --> cone["Mark node and downstream dirty"]
    cone --> visit["Later visit"]
    visit --> dirty{"Node dirty?"}
    dirty -->|yes| miss["Cannot replay"]
    dirty -->|no| hit["Replay if artifact exists"]
    miss --> run["Execute or prune"]
    run --> clear["after_step clears this node"]
</div>
""",
)

page(
    "articles/how-graphsentinel-works.html",
    "How GraphSentinel works",
    """
<h1>How GraphSentinel works</h1>
<p class="lede">The host framework still schedules nodes. GraphSentinel wraps each visit, decides whether the stored result is still valid, and optionally admits the node against a run budget.</p>
<h2>Roles</h2>
<ul>
  <li>Adapters extract the slice and translate replay, execute, and prune into host return values.</li>
  <li><code>SentinelEngine</code> hashes inputs, consults storage and the dirty set, and owns the budget and side-effect guards.</li>
  <li><code>CausalGraphTracker</code> remembers edges and the dirty cone for one run.</li>
  <li>Storage keeps artifacts by hash and execution rows by run.</li>
</ul>
<h2>One visit</h2>
<div class="mermaid">
flowchart TD
    host["Host visits a wrapped node"] --> slice["Adapter extracts selected inputs"]
    slice --> hash["Engine hashes node, slice, config, pins"]
    hash --> dirty["Observe hash and update dirty set"]
    dirty --> lookup["Look up artifact"]
    lookup --> hit{"Clean hit?"}
    hit -->|yes| replay["Return cached output"]
    hit -->|no| admit["Mode and budget decide"]
    admit --> exec["Run node and store artifact"]
    admit --> prune["Return fallback or bypass"]
</div>
<h2>What replay does not do</h2>
<p>A replay does not call the node and does not reserve budget. That is why a cache hit can still succeed after the latency deadline. Telemetry records <code>execution_mode="REPLAYED"</code> with 0 new charges, and the original execution record keeps its historical cost and latency. If a node does run again, committed <code>run_effect</code> receipts are returned without charging telemetry a second time.</p>
<h2>What a prune does not do</h2>
<p>A prune skips only the current node. Later nodes are still visited. A synthesis node can still run. If synthesis completes after any prune, the run status becomes <code>PARTIAL</code>.</p>
<h2>Where to go next</h2>
<p>Read <a href="hashing-and-memoization.html">Hashing and memoization</a>, <a href="causal-invalidation.html">Causal invalidation</a>, <a href="how-budgeting-works.html">How budgeting works</a>, and <a href="side-effects.html">How side effects work</a>.</p>
""",
)

page(
    "articles/hashing-and-memoization.html",
    "Hashing and memoization",
    """
<h1>Hashing and memoization</h1>
<p class="lede">A node is treated as a pure function of four values: node id, selected inputs, config version, and context pins.</p>
<pre><code>sha256(canonical_json({
  domain: "graphsentinel.input.v2",
  material: { node_id, selected_inputs, config_version, context_pins }
}))</code></pre>
<h2>Canonical JSON</h2>
<ul>
  <li>Mapping keys are sorted at every depth.</li>
  <li>Keys are type-tagged, so <code>1</code> and <code>"1"</code> stay distinct.</li>
  <li>Lists and tuples keep order. Dropping or reordering a slice changes the hash.</li>
  <li>Only JSON-compatible values are accepted. Other types raise <code>CanonicalizationError</code>.</li>
</ul>
<h2>Why reads matter</h2>
<p>If a node hashes the whole state, an unrelated channel change causes a miss. If it hashes too little, it can replay a stale answer. Pass the channels the node actually reads.</p>
<div class="mermaid">
flowchart TD
    slice["Selected slice"] --> canon["Canonical JSON"]
    config["config_version"] --> canon
    pins["context_pins plus graph_id"] --> canon
    node["node_id"] --> canon
    canon --> digest["SHA-256 input_hash"]
    digest --> store["Artifact store"]
</div>
<h2>Artifact lifetime</h2>
<p>Artifacts are global to the backend. They are not deleted when a node is invalidated. The dirty bit blocks replay until the node re-executes and stores a new payload, possibly under a new hash.</p>
""",
)

page(
    "articles/causal-invalidation.html",
    "Causal invalidation",
    """
<h1>Causal invalidation</h1>
<p class="lede">When one node changes, every node that depends on it must recompute. GraphSentinel records those edges per run and dirties the transitive cone.</p>
<div class="mermaid">
flowchart TD
    fetch["fetch"] --> explain["explain"]
    fetch --> quote["quote"]
    explain --> finalize["finalize"]
    change["explain hash changes"] --> dirtyE["explain dirty"]
    dirtyE --> dirtyF["finalize dirty"]
    quote --> clean["quote stays clean"]
</div>
<h2>How edges are recorded</h2>
<p>Each <code>before_step</code> call replaces that node's upstream set with <code>upstream_ids</code>. Stale parents are removed so a node is not pulled into another branch's dirty set.</p>
<h2>Baseline hashes</h2>
<p>The first hash observed for a node in a run is stored and does not dirty anything. A later different hash dirties the cone. <code>invalidate</code> dirties the cone without a hash change.</p>
<h2>Clearing dirt</h2>
<p>Successful <code>after_step</code> clears only the node that just ran. Downstream nodes stay dirty until they run too.</p>
""",
)

page(
    "articles/how-budgeting-works.html",
    "How budgeting works",
    """
<h1>How budgeting works</h1>
<p class="lede">Budgeting is per run. Admission is per node. One tracker holds the shared token, cost, and wall-clock ledger. Each cache miss asks whether this node may spend.</p>
<h2>Estimates come from you</h2>
<p>Wrap-time <code>estimated_tokens</code> and <code>estimated_cost_usd</code> are the numbers the tracker uses. Frameworks do not report predicted usage. After the node runs, it may call <code>guard.report_usage</code>. If it does not, settlement uses the reservation.</p>
<h2>Actions</h2>
<table>
  <thead><tr><th>Action</th><th>Meaning</th></tr></thead>
  <tbody>
    <tr><td><code>RUN_NORMAL</code></td><td>Estimate fits and the run is below the degradation ratio.</td></tr>
    <tr><td><code>RUN_DEGRADED</code></td><td>Run the node, expose <code>degrade_level</code>, let the node shrink work.</td></tr>
    <tr><td><code>PRUNE_SKIP</code></td><td>Do not run the node. Hold no budget.</td></tr>
  </tbody>
</table>
<div class="mermaid">
flowchart TD
    miss["Cache miss"] --> tight["Tightness = max of token, cost, time ratios"]
    tight --> skip{"Skippable and tight or unfit?"}
    skip -->|yes| prune["PRUNE_SKIP"]
    skip -->|no| synth{"Synthesis after deadline?"}
    synth -->|yes| synthRun["RUN_DEGRADED if fit or allow_partial"]
    synth -->|no| fit{"Fits spendable budget and time remains?"}
    fit -->|no| partial{"allow_partial?"}
    partial -->|yes| degrade["RUN_DEGRADED on leftover budget"]
    partial -->|no| prune
    fit -->|yes| ratio{"Past degrade_at_ratio?"}
    ratio -->|yes| degrade
    ratio -->|no| normal["RUN_NORMAL"]
</div>
<h2>Synthesis reserve</h2>
<p>Ordinary nodes may spend only <code>max_tokens - synthesis_reserve_tokens</code> and the matching cost remainder. A node with <code>is_synthesis=True</code> may spend up to the full run maxima. The reserve is shared by every synthesis node. There is no latency reserve.</p>
<h2>Who scales work</h2>
<p>The engine does not rewrite <code>max_tokens</code> or <code>top_k</code>. The node reads <code>current_budget_guard()</code> and may call <code>scale</code>.</p>
<h2>Parameter interplay</h2>
<ul>
  <li>The tightest of tokens, cost, and elapsed time sets <code>degrade_level</code>.</li>
  <li>A skippable node is pruned at level 2 or when its estimate does not fit.</li>
  <li><code>allow_partial</code> lets a required node run on leftover budget while time remains.</li>
  <li>After the deadline, ordinary live nodes prune. Synthesis can still finish. Cache hits still replay.</li>
  <li>Earlier spend changes later answers because the ledger is shared.</li>
</ul>
""",
)

page(
    "articles/side-effects.html",
    "How side effects work",
    """
<h1>How side effects work</h1>
<p class="lede">Memoized node outputs skip the node. Side-effect receipts skip an external call inside a node that still has to run.</p>
<div class="mermaid">
flowchart TD
    run["run_effect(effect_key, fn)"] --> hit{"Committed receipt?"}
    hit -->|yes| replay["Return receipt, audit replay, charge nothing"]
    hit -->|no| exec["Run fn"]
    exec --> ok{"Succeeded?"}
    ok -->|yes| commit["Store receipt and charge telemetry once"]
    ok -->|no| rollback["Roll back; retry may run fn again"]
</div>
<h2>When the node still runs</h2>
<p>A cache hit never enters this path. A dirty <code>PARTIAL_REEXEC</code> node, a live retry after <code>fail_step</code>, or a new engine with the same <code>replay_scope</code> can call the node again. Without <code>run_effect</code>, that second call would repeat the write.</p>
<h2>Failure rollback</h2>
<p>A raised callable does not commit a receipt and does not add charged tokens, cost, or latency. The failed row stays as an audit record. The next <code>run_effect</code> for that key executes again.</p>
<h2>What is not automatic</h2>
<p>GraphSentinel does not wrap HTTP clients, databases, or tools for you. Only calls that go through <code>run_effect</code> are replay-safe.</p>
""",
)

page(
    "articles/adapters.html",
    "How adapters work",
    """
<h1>How adapters work</h1>
<p class="lede">Adapters translate a host node call into engine decisions. They do not hash, store, or own the budget ledger.</p>
<div class="mermaid">
flowchart TD
    call["Host calls wrapped node"] --> consult["adapter.consult / before_step"]
    consult --> replay{"REPLAY_HIT?"}
    replay -->|yes| restore["Return cached delta or rebuilt event"]
    replay -->|no| prune{"PRUNE_SKIP?"}
    prune -->|yes| placeholder["LangGraph fallback or LlamaIndex bypass"]
    prune -->|no| bind["Bind BudgetGuard and SideEffectGuard"]
    bind --> node["Call original node"]
    node --> fail{"Node raised?"}
    fail -->|yes| failed["fail_step releases reservation"]
    fail -->|no| commit["after_step stores output"]
</div>
<h2>LangGraph</h2>
<p>The wrapper slices state by <code>reads</code>. A replay returns the stored state delta. A prune returns <code>fallback</code> or <code>{}</code>. The original node still receives state and, if it accepts it, config.</p>
<h2>LlamaIndex</h2>
<p>The wrapper finds workflow events, hashes the selected fields, and on replay rebuilds the annotated return event. A prune must return <code>bypass</code>. Steps must return an <code>Event</code> so the payload can be stored and restored.</p>
<h2>Budget guard visibility</h2>
<p>While the node runs, the adapter binds the budget and effect guards in context variables. <code>current_budget_guard()</code> and <code>current_effect_guard()</code> return them. After the call, the adapter resets the guards and commits the output. If the node raises, the adapter calls <code>fail_step</code>.</p>
""",
)

page(
    "articles/storage-model.html",
    "How storage works",
    """
<h1>How storage works</h1>
<p class="lede">Storage has three kinds of records: runs, node executions, and artifacts. The engine writes them. Adapters do not.</p>
<div class="mermaid">
flowchart TD
    engine["SentinelEngine"] --> runs["RunRecord by run_id"]
    engine --> execs["NodeExecutionRecord by run_id and node_id"]
    engine --> arts["MemoizedArtifact by input_hash"]
    arts --> replay["Later run can replay the same hash"]
</div>
<h2>Runs</h2>
<p>Creating an engine writes a run with metadata <code>mode</code> and <code>status=OK</code>. If synthesis finishes after a prune, the engine rewrites status to <code>PARTIAL</code>.</p>
<h2>Executions</h2>
<p>Each visit records status <code>completed</code>, <code>replayed</code>, <code>pruned</code>, or <code>failed</code>, plus the input hash and upstream ids. A prune stores a bookkeeping payload <code>{"pruned": true, "node_id": ...}</code>. That payload is not the adapter fallback.</p>
<h2>Artifacts</h2>
<p>Only successful live executions write artifacts. Payloads go through canonical JSON so memory and PostgreSQL round-trip the same values, including integer mapping keys.</p>
<h2>PostgreSQL transactions</h2>
<p>Each public method is one transaction. A missing run raises <code>RunNotFoundError</code> when execution rows are read or written.</p>
""",
)

page(
    "reference/configuration.html",
    "All configuration",
    """
<h1>All configuration</h1>
<p class="lede">Every user-facing setting in GraphSentinel.</p>
<h2>Install extras</h2>
<table>
  <thead><tr><th>Name</th><th>Values</th></tr></thead>
  <tbody>
    <tr><td>Python</td><td><code>&gt;=3.10</code></td></tr>
    <tr><td><code>postgres</code> extra</td><td>psycopg 3</td></tr>
    <tr><td><code>frameworks</code> extra</td><td>LangGraph and LlamaIndex pins</td></tr>
    <tr><td><code>GRAPH_SENTINEL_POSTGRES_DSN</code></td><td>Enables the live PostgreSQL test</td></tr>
  </tbody>
</table>
<h2>SentinelEngine</h2>
<table>
  <thead><tr><th>Parameter</th><th>Default</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td><code>storage</code></td><td>required</td><td><code>InMemoryStorage</code> or <code>PostgresStorage</code></td></tr>
    <tr><td><code>run_id</code></td><td>required</td><td>Non-empty run identity</td></tr>
    <tr><td><code>graph_id</code></td><td>required</td><td>Pinned into every hash</td></tr>
    <tr><td><code>mode</code></td><td><code>LIVE</code></td><td><code>LIVE</code>, <code>REPLAY_EXACT</code>, <code>PARTIAL_REEXEC</code></td></tr>
    <tr><td><code>config_version</code></td><td><code>""</code></td><td>Prompt or model generation</td></tr>
    <tr><td><code>context_pins</code></td><td><code>None</code></td><td>Merged with <code>graph_id</code></td></tr>
    <tr><td><code>tracker</code></td><td>new tracker</td><td>Optional shared <code>CausalGraphTracker</code></td></tr>
    <tr><td><code>clock</code></td><td>UTC now</td><td>Record timestamps</td></tr>
    <tr><td><code>budget_policy</code></td><td><code>None</code></td><td>Creates a tracker</td></tr>
    <tr><td><code>budget</code></td><td><code>None</code></td><td>Existing tracker; exclusive with policy</td></tr>
    <tr><td><code>replay_scope</code></td><td><code>run_id</code></td><td>Side-effect ledger scope</td></tr>
    <tr><td><code>effects</code></td><td>new ledger</td><td>Optional shared <code>SideEffectLedger</code></td></tr>
  </tbody>
</table>
<h2>before_step</h2>
<table>
  <thead><tr><th>Parameter</th><th>Default</th></tr></thead>
  <tbody>
    <tr><td><code>selected_inputs</code></td><td>required mapping</td></tr>
    <tr><td><code>upstream_ids</code></td><td><code>()</code></td></tr>
    <tr><td><code>config_version</code></td><td>engine value</td></tr>
    <tr><td><code>context_pins</code></td><td>merged onto engine pins</td></tr>
    <tr><td><code>estimated_tokens</code></td><td>required if budgeting</td></tr>
    <tr><td><code>estimated_cost_usd</code></td><td>required if budgeting</td></tr>
    <tr><td><code>is_synthesis</code></td><td><code>False</code></td></tr>
    <tr><td><code>skippable</code></td><td><code>False</code></td></tr>
  </tbody>
</table>
<h2>BudgetPolicy</h2>
<table>
  <thead><tr><th>Field</th><th>Default</th><th>Rule</th></tr></thead>
  <tbody>
    <tr><td><code>max_tokens</code></td><td>required</td><td>Positive int</td></tr>
    <tr><td><code>max_cost_usd</code></td><td>required</td><td>Positive finite float</td></tr>
    <tr><td><code>max_latency_ms</code></td><td>required</td><td>Positive finite float</td></tr>
    <tr><td><code>synthesis_reserve_tokens</code></td><td><code>0</code></td><td>Cannot exceed <code>max_tokens</code></td></tr>
    <tr><td><code>synthesis_reserve_cost</code></td><td><code>0.0</code></td><td>Cannot exceed <code>max_cost_usd</code></td></tr>
    <tr><td><code>degrade_at_ratio</code></td><td><code>0.8</code></td><td>In <code>(0, 1]</code></td></tr>
    <tr><td><code>allow_partial</code></td><td><code>True</code></td><td>Bool</td></tr>
  </tbody>
</table>
<h2>BudgetTracker</h2>
<table>
  <thead><tr><th>Parameter</th><th>Default</th></tr></thead>
  <tbody>
    <tr><td><code>policy</code></td><td>required</td></tr>
    <tr><td><code>clock</code></td><td><code>time.monotonic</code></td></tr>
  </tbody>
</table>
<h2>LangGraph wrap_node</h2>
<table>
  <thead><tr><th>Parameter</th><th>Default</th></tr></thead>
  <tbody>
    <tr><td><code>node_id</code>, <code>node</code></td><td>required</td></tr>
    <tr><td><code>upstream_ids</code></td><td><code>()</code></td></tr>
    <tr><td><code>reads</code></td><td><code>()</code> means whole state</td></tr>
    <tr><td><code>estimated_tokens</code></td><td><code>None</code></td></tr>
    <tr><td><code>estimated_cost_usd</code></td><td><code>None</code></td></tr>
    <tr><td><code>is_synthesis</code></td><td><code>False</code></td></tr>
    <tr><td><code>skippable</code></td><td><code>False</code></td></tr>
    <tr><td><code>fallback</code></td><td><code>None</code> becomes <code>{}</code></td></tr>
  </tbody>
</table>
<h2>LlamaIndex wrap_step</h2>
<table>
  <thead><tr><th>Parameter</th><th>Default</th></tr></thead>
  <tbody>
    <tr><td><code>node_id</code></td><td>required</td></tr>
    <tr><td><code>upstream_ids</code>, <code>reads</code></td><td><code>()</code></td></tr>
    <tr><td>estimates, <code>is_synthesis</code>, <code>skippable</code></td><td>same as LangGraph</td></tr>
    <tr><td><code>bypass</code></td><td><code>None</code>; required if the step is pruned</td></tr>
  </tbody>
</table>
<h2>Storage</h2>
<table>
  <thead><tr><th>Backend</th><th>Configuration</th></tr></thead>
  <tbody>
    <tr><td><code>InMemoryStorage()</code></td><td>No arguments</td></tr>
    <tr><td><code>PostgresStorage.connect(dsn)</code></td><td>PostgreSQL DSN string</td></tr>
    <tr><td><code>PostgresStorage(connection)</code></td><td>Existing psycopg-style connection</td></tr>
  </tbody>
</table>
""",
)

page(
    "reference/engine.html",
    "SentinelEngine",
    """
<h1>SentinelEngine</h1>
<p>Create one engine per run. Adapters call <code>before_step</code> and <code>after_step</code>.</p>
<h2>Properties</h2>
<ul>
  <li><code>mode</code> — get or set the execution mode</li>
  <li><code>storage</code>, <code>tracker</code>, <code>budget</code>, <code>effects</code></li>
  <li><code>partial</code> — true after synthesis completes following a prune</li>
  <li><code>run_id</code>, <code>graph_id</code>, <code>replay_scope</code></li>
</ul>
<h2>Methods</h2>
<ul>
  <li><code>before_step(...)</code> returns <code>StepDecision</code></li>
  <li><code>after_step(node_id, output)</code> stores the live result</li>
  <li><code>fail_step(node_id)</code> records failure and releases the reservation</li>
  <li><code>invalidate(node_id)</code> dirties the downstream cone</li>
  <li><code>invalidation_set()</code> returns dirty node ids</li>
  <li><code>pending_guard(node_id)</code> returns the in-flight budget guard</li>
  <li><code>pending_effect_guard(node_id)</code> returns the in-flight effect guard</li>
  <li><code>telemetry()</code> returns node-visit telemetry</li>
  <li><code>run_summary()</code> returns a <code>RunSummary</code></li>
</ul>
<p><code>diff_runs(baseline, candidate)</code> compares two summaries: replayed vs live vs pruned nodes, side effects skipped, and budget saved.</p>
<h2>BudgetGuard</h2>
<ul>
  <li><code>degrade_level</code>, <code>reserved_tokens</code>, <code>reserved_cost_usd</code></li>
  <li><code>scale(value)</code></li>
  <li><code>report_usage(tokens, cost_usd)</code></li>
</ul>
<p><code>current_budget_guard()</code> returns the guard for the node that is executing, or <code>None</code>.</p>
<h2>SideEffectGuard</h2>
<p><code>run_effect(effect_key, fn, tokens=0, cost_usd=0.0)</code> returns a committed receipt or runs <code>fn</code>. <code>report_usage(effect_key, tokens, cost_usd)</code> stores actuals after the call. <code>current_effect_guard()</code> returns the guard for the node that is executing, or <code>None</code>.</p>
""",
)

page(
    "reference/budget.html",
    "Budget API",
    """
<h1>Budget API</h1>
<h2>BudgetPolicy</h2>
<p>Frozen run limits. See <a href="configuration.html">All configuration</a> for fields and validation.</p>
<h2>BudgetTracker</h2>
<ul>
  <li><code>decide(...)</code> returns an action without holding budget</li>
  <li><code>reserve(node_id, ...)</code> decides and holds a grant</li>
  <li><code>record_usage(node_id, tokens, cost_usd)</code> settles a reservation</li>
  <li><code>release(node_id)</code> drops a reservation without settling usage</li>
  <li><code>note_replay(tokens, cost_usd)</code> records skipped historical usage without charging it</li>
  <li><code>committed_tokens()</code>, <code>committed_cost_usd()</code></li>
  <li><code>saved_tokens()</code>, <code>saved_cost_usd()</code></li>
  <li><code>elapsed_ms()</code>, <code>deadline_exceeded()</code>, <code>degrade_level()</code></li>
</ul>
<h2>BudgetDecision</h2>
<p>Fields: <code>action</code>, <code>degrade_level</code>, <code>reserved_tokens</code>, <code>reserved_cost_usd</code>, <code>reason</code>.</p>
<h2>Estimate rules</h2>
<p>Admission estimates require positive tokens and positive cost. Settlement allows zero. A second reservation for the same node id is rejected until settlement or <code>release</code>.</p>
""",
)

page(
    "reference/effects.html",
    "Side-effect API",
    """
<h1>Side-effect API</h1>
<h2>SideEffectLedger</h2>
<ul>
  <li>Keys: <code>(scope, node_id, input_hash, effect_key)</code></li>
  <li><code>get</code>, <code>committed_receipt</code>, <code>list_records</code></li>
  <li><code>audit_log()</code>, <code>telemetry()</code></li>
  <li><code>charged_tokens()</code>, <code>charged_cost_usd()</code>, <code>charged_latency_ms()</code></li>
</ul>
<h2>SideEffectGuard</h2>
<ul>
  <li><code>run_effect(effect_key, fn, tokens=0, cost_usd=0.0)</code> stores the estimate and measured latency</li>
  <li><code>report_usage(effect_key, tokens, cost_usd)</code> stores actual tokens and cost after the call</li>
  <li><code>replayed_keys</code>, <code>executed_keys</code>, <code>was_replayed(effect_key)</code></li>
  <li>Visit charges: <code>charged_tokens</code>, <code>charged_cost_usd</code>, <code>charged_latency_ms</code></li>
</ul>
<p><code>current_effect_guard()</code> returns the guard bound by the adapter, or <code>None</code>.</p>
<h2>Statuses</h2>
<p><code>EffectStatus</code>: <code>pending</code>, <code>committed</code>, <code>failed</code>. <code>EffectOutcome</code>: <code>executed</code>, <code>replayed</code>, <code>rolled_back</code>.</p>
""",
)

page(
    "reference/storage.html",
    "Storage API",
    """
<h1>Storage API</h1>
<h2>StorageBackend</h2>
<ul>
  <li><code>save_run</code> / <code>get_run</code></li>
  <li><code>save_node_execution</code> / <code>get_node_execution</code> / <code>list_node_executions</code></li>
  <li><code>save_artifact</code> / <code>get_artifact</code> / <code>delete_artifact</code></li>
</ul>
<h2>InMemoryStorage</h2>
<p>No constructor arguments. Thread-safe with a reentrant lock.</p>
<h2>PostgresStorage</h2>
<ul>
  <li><code>connect(dsn)</code></li>
  <li><code>ensure_schema()</code></li>
  <li><code>close()</code>, context manager support</li>
</ul>
<p>See the <a href="../tutorials/storage.html">storage tutorial</a> for DSN and connection rules.</p>
""",
)

page(
    "reference/adapters.html",
    "Adapter API",
    """
<h1>Adapter API</h1>
<h2>FrameworkAdapter</h2>
<p>Construct with a <code>SentinelEngine</code>. Subclasses implement <code>wrap_node</code>. Shared helpers: <code>consult</code> and <code>commit</code>.</p>
<h2>LangGraphAdapter.wrap_node</h2>
<p>Returns a sync or async callable suitable for <code>StateGraph.add_node</code>.</p>
<h2>LlamaIndexAdapter</h2>
<p><code>wrap_step</code> is the decorator form. <code>wrap_node</code> forwards to it. Place the decorator under <code>@step</code>.</p>
""",
)

page(
    "reference/hashing.html",
    "Hashing API",
    """
<h1>Hashing API</h1>
<ul>
  <li><code>INPUT_HASH_DOMAIN</code> — <code>graphsentinel.input.v2</code></li>
  <li><code>canonical_json(value)</code></li>
  <li><code>to_jsonable</code> / <code>from_jsonable</code></li>
  <li><code>compute_input_hash(node_id, selected_inputs, config_version, context_pins=None)</code></li>
</ul>
<h2>CausalGraphTracker</h2>
<ul>
  <li><code>record_edge</code>, <code>set_upstream</code></li>
  <li><code>observe_input_hash</code>, <code>seed_input_hash</code></li>
  <li><code>invalidate</code>, <code>dirty_nodes</code>, <code>is_dirty</code>, <code>clear_dirty</code></li>
  <li><code>upstream_of</code>, <code>downstream_of</code>, <code>transitive_downstream</code></li>
  <li><code>last_input_hash</code></li>
</ul>
""",
)

page(
    "reference/errors.html",
    "Errors and statuses",
    """
<h1>Errors and statuses</h1>
<table>
  <thead><tr><th>Name</th><th>When</th></tr></thead>
  <tbody>
    <tr><td><code>ReplayUnavailable</code></td><td>Exact or partial replay cannot reproduce a node</td></tr>
    <tr><td><code>CanonicalizationError</code></td><td>A value cannot be hashed as canonical JSON</td></tr>
    <tr><td><code>StorageError</code></td><td>Stored payload or row shape is invalid</td></tr>
    <tr><td><code>RunNotFoundError</code></td><td>Execution rows touched for an unknown run</td></tr>
    <tr><td><code>ValueError</code></td><td>Missing budget estimates, invalid policy, duplicate reservation</td></tr>
    <tr><td><code>TypeError</code></td><td>LlamaIndex prune without bypass, or a step that returns a non-event</td></tr>
  </tbody>
</table>
<h2>NodeStatus</h2>
<p><code>completed</code>, <code>replayed</code>, <code>invalidated</code>, <code>pruned</code>, <code>failed</code>.</p>
<h2>StepAction</h2>
<p><code>REPLAY_HIT</code>, <code>EXECUTE</code>, <code>PRUNE_SKIP</code>.</p>
<h2>Run status</h2>
<p>Engine metadata starts as <code>OK</code> and becomes <code>PARTIAL</code> when synthesis completes after a prune.</p>
""",
)


def main() -> None:
    for path, title, body in PAGES:
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html_page(path, title, body), encoding="utf-8")
    print(f"wrote {len(PAGES)} pages")


if __name__ == "__main__":
    main()
