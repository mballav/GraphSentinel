# GraphSentinel

Framework-neutral runtime add-on for GenAI graph execution. The core hashes node inputs, stores memoized outputs, and invalidates the downstream cone when a prompt, config, or upstream slice changes. `SentinelEngine` decides replay versus execution. LangGraph and LlamaIndex adapters translate channels and workflow events into that engine; the core does not import either framework.

An optional run budget sits on the same path. On a cache miss the engine reserves tokens and cost, then tells the node to run normally, run degraded, or skip.

A side-effect ledger sits on the same execute path. Nodes wrap external API calls, DB/S3 writes, and tool calls with `run_effect`. A committed receipt is reused on retry or re-execution, and replayed effects do not charge tokens, cost, or latency again. When the engine uses `PostgresStorage`, those receipts are stored in PostgreSQL so a later process can reuse them.

Published HTML documentation is hosted at [https://mballav.github.io/GraphSentinel/](https://mballav.github.io/GraphSentinel/). The same pages live in [`docs/index.html`](docs/index.html) and can be served locally with any static file server. Source is at [https://github.com/mballav/GraphSentinel](https://github.com/mballav/GraphSentinel).

## Modules

| Module | Role |
| --- | --- |
| `graphsentinel.core.hashing` | Canonical JSON, `compute_input_hash`, `CausalGraphTracker` |
| `graphsentinel.core.models` | `RunRecord`, `NodeExecutionRecord`, `MemoizedArtifact`, `TelemetryRecord`, `RunSummary` |
| `graphsentinel.core.storage` | `StorageBackend`, `InMemoryStorage`, `PostgresStorage`, including side-effect receipts |
| `graphsentinel.core.engine` | `SentinelEngine.before_step` / `after_step` in `LIVE`, `REPLAY_EXACT`, and `PARTIAL_REEXEC` |
| `graphsentinel.core.budget` | `BudgetPolicy` and `BudgetTracker` for token, cost, and latency limits |
| `graphsentinel.core.effects` | `SideEffectLedger` and `SideEffectGuard.run_effect` for replay-safe external calls |
| `graphsentinel.adapters` | `FrameworkAdapter`, LangGraph node wrapper, LlamaIndex `@step` wrapper |

## How GraphSentinel works

The host framework still owns scheduling. GraphSentinel wraps each node. On every visit the adapter extracts the slice the node reads, asks the engine what to do, and then either returns a cached result, runs the node, or returns a prune placeholder.

The diagrams below are split so each one fits in a Markdown preview. After any outcome, the host continues to the next node.

**1. Start the run and hash the visit**

```mermaid
flowchart TD
    startRun["Create engine for one run"] --> wrap["Wrap each node"]
    wrap --> visit["Host visits a node"]
    visit --> slice["Adapter extracts slice and parents"]
    slice --> hash["Hash node, slice, config, pins"]
    hash --> observe["Record edges and observe hash"]
    observe --> dirty{"Hash changed or invalidated?"}
    dirty -->|yes| markDirty["Mark node and downstream dirty"]
    dirty -->|no| lookup["Look up artifact by hash"]
    markDirty --> lookup
```

**2. Replay, refuse, or admit a live call**

```mermaid
flowchart TD
    lookup["Artifact lookup"] --> hit{"Clean cache hit?"}
    hit -->|yes| replay["REPLAY_HIT: return cache"]
    hit -->|no| mode{"Execution mode"}
    mode -->|REPLAY_EXACT| refuse["ReplayUnavailable"]
    mode -->|PARTIAL_REEXEC and clean| refuse
    mode -->|LIVE or dirty PARTIAL_REEXEC| budgetOn{"Budget configured?"}
    budgetOn -->|no| execute["EXECUTE"]
    budgetOn -->|yes| reserve["Reserve token and cost estimates"]
    reserve --> action{"Budget action"}
    action -->|RUN_NORMAL| execute
    action -->|RUN_DEGRADED| degraded["EXECUTE degraded"]
    action -->|PRUNE_SKIP| prune["Skip node"]
```

**3. Finish the visit**

Replay and prune return immediately:

```mermaid
flowchart TD
    replay["REPLAY_HIT"] --> replayDone["Return cached output"]
    replayDone --> nextA["Host continues"]
```

```mermaid
flowchart TD
    prune["PRUNE_SKIP"] --> fallback["Return fallback or bypass"]
    fallback --> nextB["Host continues"]
```

A live call stores its result:

```mermaid
flowchart TD
    execute["EXECUTE or EXECUTE degraded"] --> scale["Degraded node may call guard.scale"]
    scale --> runNode["Adapter calls the node"]
    runNode --> effect["Node may call guard.run_effect"]
    effect --> report["Node may report usage"]
    report --> after["after_step stores artifact"]
    after --> nextC["Host continues"]
```

A prune skips only the current node. Later nodes are still visited and decided on their own. A cache hit can still replay after the latency deadline. A synthesis node can still run after optional work has been skipped.

## Execution flow

### 1. Start a run

Create one `SentinelEngine` per graph run. Pass storage, `run_id`, `graph_id`, and optionally `config_version`, `context_pins`, an execution mode, and a budget.

```python
from graphsentinel import BudgetPolicy, InMemoryStorage, SentinelEngine

engine = SentinelEngine(
    InMemoryStorage(),
    run_id="run-1",
    graph_id="support",
    config_version="v1",
    context_pins={"model": "gpt-example", "corpus": "kb-2026-12"},
    budget_policy=BudgetPolicy(
        max_tokens=8_000,
        max_cost_usd=0.50,
        max_latency_ms=15_000,
        synthesis_reserve_tokens=1_500,
        synthesis_reserve_cost=0.10,
    ),
)
```

The engine writes a `RunRecord` with status `OK`. If a budget policy is present, it also creates one `BudgetTracker` for the whole run. That tracker owns the shared token, cost, and wall-clock ledger.

### 2. Wrap nodes

Adapters do not change graph topology. They wrap the callable the host will invoke.

LangGraph:

```python
from graphsentinel.adapters.langgraph import LangGraphAdapter

adapter = LangGraphAdapter(engine)
graph.add_node(
    "quote",
    adapter.wrap_node(
        "quote",
        quote,
        upstream_ids=("fetch",),
        reads=("docs",),
        estimated_tokens=400,
        estimated_cost_usd=0.02,
        skippable=True,
        fallback={"quote": ""},
    ),
)
```

LlamaIndex:

```python
from graphsentinel.adapters.llamaindex import LlamaIndexAdapter

adapter = LlamaIndexAdapter(engine)

@step
@adapter.wrap_step(
    node_id="quote",
    upstream_ids=("fetch",),
    reads=("docs",),
    estimated_tokens=400,
    estimated_cost_usd=0.02,
    skippable=True,
    bypass=QuoteEvent(quote=""),
)
async def quote(self, ev: DocsEvent) -> QuoteEvent:
    ...
```

`reads` selects the slice that enters the input hash. `upstream_ids` records causal edges. `estimated_tokens` and `estimated_cost_usd` are caller-supplied; LangGraph and LlamaIndex do not report predicted usage. `is_synthesis` and `skippable` default to `False`.

### 3. Visit a node

When the host reaches a wrapped node, the adapter:

1. Builds `selected_inputs` from the named channels or event fields.
2. Calls `before_step`.
3. Acts on the returned `StepAction`.

`before_step` always hashes first:

```text
sha256(canonical_json({
  domain, node_id, selected_inputs, config_version, context_pins
}))
```

It then records the node's upstream set and observes the hash. The first hash seen for a node in a run is the baseline. A later different hash, or an explicit `invalidate`, marks that node and every transitive downstream node dirty.

### 4. Replay, execute, or prune

The engine returns one of three step actions.

| Step action | When it is chosen | What the adapter does |
| --- | --- | --- |
| `REPLAY_HIT` | An artifact exists for this `input_hash` and the node is not dirty | Return the cached output. Do not call the node. Do not reserve budget. Telemetry records `execution_mode="REPLAYED"` with 0 new token or cost charges. |
| `EXECUTE` | Cache miss or dirty node, and the mode allows a live call | Call the node, then `after_step`. |
| `PRUNE_SKIP` | Budget admission refused this cache miss | Skip the node and return a placeholder. |

Replay is checked before budget. A stored result can still be reused after tokens, cost, or time are exhausted. The original execution record keeps its historical token, cost, and latency attribution. `engine.run_summary()` and `diff_runs()` report replayed, live, and pruned nodes, skipped side effects, and budget saved.

If the visit is not a replay, the execution mode decides whether a live call is allowed:

| Mode | Cache hit on a clean node | Cache miss or dirty node |
| --- | --- | --- |
| `LIVE` | Replay | Execute, subject to budget |
| `REPLAY_EXACT` | Replay | Raise `ReplayUnavailable` |
| `PARTIAL_REEXEC` | Replay | Re-execute only if the node is dirty; otherwise raise `ReplayUnavailable` |

### 5. Run the node

On `EXECUTE`, the adapter binds a `BudgetGuard` and a `SideEffectGuard` for the duration of the call. The node can read them with `current_budget_guard()` and `current_effect_guard()`. If the budget action is `RUN_DEGRADED`, the budget guard carries `degrade_level` 1 or 2. GraphSentinel does not rewrite `max_tokens` or retrieval `top_k` by itself. The node shrinks those values if it chooses to, typically with `guard.scale(...)`.

While the node runs, wrap each external operation:

```python
from graphsentinel import current_effect_guard

effect_guard = current_effect_guard()
if effect_guard is not None:
    receipt = effect_guard.run_effect(
        "llm.complete",
        lambda: client.complete(prompt),
        tokens=400,
        cost_usd=0.02,
    )
    usage = receipt["usage"]
    effect_guard.report_usage(
        "llm.complete",
        tokens=usage["total_tokens"],
        cost_usd=usage["cost_usd"],
    )
```

`tokens` and `cost_usd` on `run_effect` are estimates stored with the receipt. After the call returns, `report_usage` stores the actual tokens and cost. GraphSentinel measures `latency_ms` itself. A committed key returns the stored receipt and does not call the function again. That covers a retry after a partial failure, a `PARTIAL_REEXEC` visit of the same `(replay_scope, node_id, input_hash, effect_key)`, and a later engine that reuses the original `replay_scope`. If the callable raises, the attempt is rolled back and a later retry may run it again.

After the node returns, it may report actual usage:

```python
guard = current_budget_guard()
if guard is not None:
    top_k = guard.scale(8)
    guard.report_usage(tokens=320, cost_usd=0.018)
```

The adapter then calls `after_step`. The engine settles the reservation, stores the output as a `MemoizedArtifact` keyed by `input_hash`, records the node as `COMPLETED`, and clears that node's dirty bit. Artifacts are global to storage, so a later run with the same hash can replay them.

If the node never reports usage, settlement uses effect actuals when the node called `report_usage` on an effect, otherwise the effect estimates, otherwise the reserved wrap-time estimate. A visit that only replayed effects settles 0.

If the node raises, the adapter calls `fail_step`. That records `FAILED`, releases the budget reservation without settling it, and leaves committed receipts in the ledger for the retry.

### 6. Skip a node

On `PRUNE_SKIP`, the engine records the node as `PRUNED` and holds no budget. The adapter does not call the node.

- LangGraph returns the wrap-time `fallback` mapping, or `{}` if none was given.
- LlamaIndex returns the wrap-time `bypass` event. A prune without `bypass` raises, because the next step is waiting for a typed event.

The host graph continues. Downstream nodes still run, replay, or prune according to their own visits. If a later synthesis node completes after any prune, the run status becomes `PARTIAL`.

### 7. Invalidation across visits

Mappings hash independently of key order. Integer keys are tagged, so a `dict[int, ...]` channel hashes stably and `1` stays distinct from `"1"`. Lists keep their order, so dropping or reordering a slice produces a new hash.

`context_pins` holds identity that is not inside the slice: graph id, prompt-template revision, model name, corpus version. The engine always pins `graph_id`.

```text
selected slice + config + pins
        |
        v
 compute_input_hash --------------> artifact store (keyed by input_hash)
        |
        v
 CausalGraphTracker -- edges ----> dirty transitive cone for this run_id
```

Artifacts stay addressable by the old hash. An unchanged slice still replays. A dirty node cannot replay, even if an old artifact exists, until it re-executes and clears its dirty bit.

## Budget implementation

Budgeting is per run, and admission is per node. One `BudgetTracker` holds the shared limits. Each cache miss asks that tracker whether **this** node may spend.

Replay never enters the budget path. A node that is about to run live must supply estimates when a budget is configured.

### Policy parameters

Set these on `BudgetPolicy` and pass the policy to `SentinelEngine`, or pass an existing `BudgetTracker`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `max_tokens` | required | Run-wide token ceiling |
| `max_cost_usd` | required | Run-wide cost ceiling |
| `max_latency_ms` | required | Run-wide wall-clock deadline, measured from tracker creation |
| `synthesis_reserve_tokens` | `0` | Tokens ordinary nodes may not spend |
| `synthesis_reserve_cost` | `0.0` | Cost ordinary nodes may not spend |
| `degrade_at_ratio` | `0.8` | Fraction of tokens, cost, or time at which the run becomes tight |
| `allow_partial` | `True` | Whether a required node may run degraded when its full estimate does not fit and time remains |

The reserve cannot exceed the matching run maximum. `degrade_at_ratio` must be greater than 0 and at most 1.

There is no separate token or cost cap per node. A node is judged against what the run still has left.

### What each node contributes

These values are set when the node is wrapped. They are not inferred from LangGraph or LlamaIndex.

| Node flag | Default | Effect |
| --- | --- | --- |
| `estimated_tokens` | required if budgeting | Tokens reserved before the node runs |
| `estimated_cost_usd` | required if budgeting | Cost reserved before the node runs |
| `is_synthesis` | `False` | Node may spend the synthesis reserve; after the deadline it may still run degraded |
| `skippable` | `False` | Node is dropped as soon as the run is at a limit or the estimate does not fit |

Leave synthesis nodes at `skippable=False`. The tracker checks `skippable` first. A node marked both synthesis and skippable can be pruned before the synthesis rules run.

### Ledger, reservation, and settlement

Committed usage is settled usage plus outstanding reservations. Two nodes that start together cannot both reserve the same remaining tokens.

**Admission for one cache miss**

```mermaid
flowchart TD
    miss["Cache miss"] --> estimate["Use wrap-time estimates"]
    estimate --> ratios["Tightness = max of token, cost, time ratios"]
    ratios --> skipCheck{"Skippable and tight or unfit?"}
    skipCheck -->|yes| prune["PRUNE_SKIP"]
    skipCheck -->|no| synthDeadline{"Synthesis and deadline passed?"}
    synthDeadline -->|yes| synthFit{"Fits or allow_partial?"}
    synthFit -->|yes| degrade2["RUN_DEGRADED level 2"]
    synthFit -->|no| prune
    synthDeadline -->|no| fits{"Fits spendable budget and time remains?"}
    fits -->|no| partial{"allow_partial and time remains?"}
    partial -->|yes| degradePartial["RUN_DEGRADED on leftover budget"]
    partial -->|no| prune
    fits -->|yes| tight{"At or past degrade_at_ratio?"}
    tight -->|yes| degradeFit["RUN_DEGRADED"]
    tight -->|no| normal["RUN_NORMAL"]
```

**Hold and settle**

```mermaid
flowchart TD
    allowed["RUN_NORMAL or RUN_DEGRADED"] --> hold["Hold grant under node_id"]
    hold --> run["Node runs"]
    run --> settle["record_usage adds actual spend"]
```

A `PRUNE_SKIP` decision holds no tokens or cost.

`reserve` is atomic. A second reservation for the same `node_id` is rejected until the first one is settled. `PRUNE_SKIP` holds nothing.

After the node finishes, `record_usage` releases the held estimate and adds the actual tokens and cost. Actual usage may exceed the reservation. Later nodes then see the new committed totals.

### Budget actions

| Action | Meaning | What happens |
| --- | --- | --- |
| `RUN_NORMAL` | The estimate fits and the run is below `degrade_at_ratio` | Reserve the full estimate. `degrade_level` is 0. |
| `RUN_DEGRADED` | The run is tight, the estimate does not fit but partial work is allowed, or synthesis is still finishing after the deadline | Still execute the node. Expose `degrade_level` on the guard. |
| `PRUNE_SKIP` | This node may not spend | Do not call the node. Return the adapter placeholder. |

`RUN_DEGRADED` does not shrink the node automatically. The node reads `current_budget_guard()` and may call `scale`:

| `degrade_level` | When it appears | `scale(value)` |
| --- | --- | --- |
| 0 | Below the degradation threshold | Keep `value` |
| 1 | Tightness is at least `degrade_at_ratio` and below 1, or a required node is running partial | `max(1, value // 2)` |
| 2 | Tokens, cost, or time have reached the run limit | `max(1, value // 4)` |

If the node ignores the guard, it still runs at full size. The reservation is the only automatic spend control.

### How the parameters interact

Tightness is the largest of three ratios:

```text
max(
  committed_tokens / max_tokens,
  committed_cost_usd / max_cost_usd,
  elapsed_ms / max_latency_ms
)
```

The tightest resource wins. A run can be at level 1 because time is at 80 percent even if tokens and cost are still low.

**Spendable budget.** Ordinary nodes may spend only:

```text
max_tokens - synthesis_reserve_tokens
max_cost_usd - synthesis_reserve_cost
```

A node with `is_synthesis=True` may spend up to the full `max_tokens` and `max_cost_usd`. The reserve is a hold-back on the same run totals. It is shared by every synthesis node. There is no latency reserve.

`degrade_at_ratio`**.** Below this ratio, a fitting node gets `RUN_NORMAL`. At or above it, a fitting node gets `RUN_DEGRADED`. Raising the ratio delays degradation. Setting it to `1` means nodes stay normal until a limit is actually reached.

`skippable`**.** A skippable node is pruned when tightness is already at level 2, or when its estimate does not fit. That is how optional branches such as citation or quote extraction are dropped first. A required node with `skippable=False` follows the stricter fit and `allow_partial` rules.

`allow_partial`**.** If a required node's estimate does not fit and time remains, `True` runs it degraded and grants only the leftover tokens and cost. `False` prunes it. After the deadline, `allow_partial` no longer keeps ordinary required nodes alive. Synthesis is the exception: after the deadline it still runs degraded when the token and cost estimate fits, or when `allow_partial` is `True`.

**Latency.** Time is one run clock. A node that starts after `max_latency_ms` does not fit, even if tokens and cost remain. Cache hits still replay. Synthesis can still finish. Other live nodes are pruned.

**Estimates versus actual usage.** Admission uses the wrap-time estimate. A large estimate can prune a node even if the node would have spent less. After the node runs, reported usage replaces the reservation. Under-reporting frees budget for later nodes. Over-reporting can push later nodes into degradation or prune.

**Earlier nodes change later answers.** Because the ledger is shared, a node that spends 80 of 100 tokens can force the next fitting node into `RUN_DEGRADED`, and can prune a later skippable node whose own estimate is small.

### Worked example

Policy: 100 max tokens, 40 reserved for synthesis, `degrade_at_ratio=0.8`, `allow_partial=False`.

1. `fetch` estimates 50 tokens, is required, and the run is still below 80 percent. Action: `RUN_NORMAL`. After settlement, 50 tokens are committed. Ordinary nodes may still spend 10 of the remaining non-reserve tokens.
2. `quote` estimates 30 tokens and is skippable. 50 + 30 exceeds the 60-token ordinary cap, so the estimate does not fit. Action: `PRUNE_SKIP`. The adapter returns the fallback. No tokens are held.
3. `synthesize` estimates 30 tokens and is synthesis. It may use the reserve, and 50 + 30 is within 100. Tightness is 50 percent, so the action is `RUN_NORMAL`. The answer still runs.
4. Because a prune happened and synthesis completed, the run is marked `PARTIAL`.

If `quote` had been required and `allow_partial=True`, step 2 would have run degraded and received only the 10 ordinary tokens still available.

### Downstream nodes after a prune

A prune is a decision about one node. GraphSentinel does not cancel the downstream cone. Later nodes are visited because:

- A sibling branch may still be required, especially synthesis.
- A later node may be cheaper and still fit.
- A later node may be a cache hit and spend nothing.
- A join node may still need to combine a fallback with a real result.

After the deadline, later live non-synthesis nodes usually prune on their own visit. Synthesis and cache hits can still proceed.

## Install

```bash
pip install -e ".[dev]"
pip install -e ".[dev,postgres]"
pip install -e ".[dev,frameworks]"
```

PostgreSQL uses a dedicated connection and commits after each call. Install it with the `postgres` extra. The same protocol is implemented in memory for tests and single-process runs. Side-effect receipts, audit rows, and effect telemetry use that same backend.

## Tests

```bash
pytest
```

The PostgreSQL behavioral test runs when `GRAPH_SENTINEL_POSTGRES_DSN` is set. SQL shape and row mapping are covered without a database.

## Layout

```text
graphsentinel/
  core/
    hashing.py    # canonical serializer, input hash, causal invalidation
    models.py     # run, node execution, and artifact records
    storage.py    # StorageBackend, InMemoryStorage, PostgresStorage, side-effect rows
    engine.py     # SentinelEngine, BudgetGuard, SideEffectGuard binding
    budget.py     # BudgetPolicy, BudgetTracker, BudgetAction
    effects.py    # SideEffectLedger, run_effect, telemetry audit
  adapters/
    base.py       # FrameworkAdapter
    langgraph.py  # StateGraph node wrapper
    llamaindex.py # Workflow @step wrapper
  tests/
    test_memoization.py
    test_engine.py
    test_budget.py
    test_effects.py
    test_replay_accounting.py
    test_adapters.py
```

Hash, storage, replay, budget, and side-effect rules stay in the core.
