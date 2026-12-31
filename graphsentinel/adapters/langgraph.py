"""LangGraph node wrapper.

The wrapper reads the named channels, asks the engine, and either returns the
cached state delta or runs the node and stores that delta. On ``PRUNE_SKIP``
it returns the fallback delta and does not call the node. While the node
runs, ``current_budget_guard()`` exposes ``degrade_level`` and
``current_effect_guard()`` exposes ``run_effect``. A raised node calls
``fail_step`` so a retry can reuse committed receipts.
"""

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from graphsentinel.adapters.base import FrameworkAdapter
from graphsentinel.core.engine import (
    bind_budget_guard,
    bind_effect_guard,
    reset_budget_guard,
    reset_effect_guard,
)
from graphsentinel.core.models import StepAction


def _slice_state(state: Mapping[Any, Any], reads: Sequence[str]) -> dict[Any, Any]:
    if not reads:
        return dict(state)
    return {key: state[key] for key in reads if key in state}


def _call_node(node: Callable[..., Any], state: Any, config: Any) -> Any:
    if config is None:
        return node(state)
    try:
        signature = inspect.signature(node)
    except (TypeError, ValueError):
        return node(state)
    parameters = [
        parameter
        for name, parameter in signature.parameters.items()
        if name != "self"
    ]
    accepts_config = any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters
    ) or len(parameters) >= 2
    if accepts_config:
        return node(state, config)
    return node(state)


def _fallback_delta(fallback: Mapping[str, Any] | None) -> dict[str, Any]:
    if fallback is None:
        return {}
    return dict(fallback)


class LangGraphAdapter(FrameworkAdapter):
    """Wraps StateGraph node functions."""

    def wrap_node(
        self,
        node_id: str,
        node: Callable[..., Any],
        *,
        upstream_ids: Sequence[str] = (),
        reads: Sequence[str] = (),
        estimated_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        is_synthesis: bool = False,
        skippable: bool = False,
        fallback: Mapping[str, Any] | None = None,
    ) -> Callable[..., Any]:
        upstream = tuple(upstream_ids)
        channels = tuple(reads)
        pruned = _fallback_delta(fallback)

        def decide(state: Mapping[Any, Any]) -> Any:
            return self.consult(
                node_id,
                _slice_state(state, channels),
                upstream,
                estimated_tokens=estimated_tokens,
                estimated_cost_usd=estimated_cost_usd,
                is_synthesis=is_synthesis,
                skippable=skippable,
            )

        if inspect.iscoroutinefunction(node):

            async def async_wrapped(
                state: Mapping[Any, Any],
                config: Optional[RunnableConfig] = None,
            ) -> Any:
                decision = decide(state)
                if decision.action == StepAction.REPLAY_HIT:
                    return decision.cached_output
                if decision.action == StepAction.PRUNE_SKIP:
                    return dict(pruned)
                budget_token = bind_budget_guard(self.engine.pending_guard(node_id))
                effect_token = bind_effect_guard(self.engine.pending_effect_guard(node_id))
                try:
                    output = await _call_node(node, state, config)
                except Exception:
                    self.engine.fail_step(node_id)
                    raise
                finally:
                    reset_effect_guard(effect_token)
                    reset_budget_guard(budget_token)
                self.commit(node_id, output)
                return output

            return async_wrapped

        def sync_wrapped(
            state: Mapping[Any, Any],
            config: Optional[RunnableConfig] = None,
        ) -> Any:
            decision = decide(state)
            if decision.action == StepAction.REPLAY_HIT:
                return decision.cached_output
            if decision.action == StepAction.PRUNE_SKIP:
                return dict(pruned)
            budget_token = bind_budget_guard(self.engine.pending_guard(node_id))
            effect_token = bind_effect_guard(self.engine.pending_effect_guard(node_id))
            try:
                output = _call_node(node, state, config)
            except Exception:
                self.engine.fail_step(node_id)
                raise
            finally:
                reset_effect_guard(effect_token)
                reset_budget_guard(budget_token)
            self.commit(node_id, output)
            return output

        return sync_wrapped
