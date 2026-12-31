"""LlamaIndex Workflow ``@step`` wrapper.

Place it under ``@step`` so the workflow still sees the original event
annotations::

    @step
    @adapter.wrap_step(node_id="fetch", reads=("topic",))
    async def fetch(self, ev: StartEvent) -> DocsEvent:
        ...

The engine stores a JSON payload. On a replay hit the wrapper builds the
original event class again and returns it, so the workflow routes it the
same way as a live return. While the step runs, ``current_effect_guard()``
exposes ``run_effect``. A raised step calls ``fail_step``.
"""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable, Sequence
from typing import Any, Union, get_args, get_origin, get_type_hints

from workflows.events import Event

from graphsentinel.adapters.base import FrameworkAdapter
from graphsentinel.core.engine import (
    bind_budget_guard,
    bind_effect_guard,
    reset_budget_guard,
    reset_effect_guard,
)
from graphsentinel.core.models import StepAction


def _resolved_annotations(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        return get_type_hints(fn, include_extras=True)
    except Exception:
        return dict(getattr(fn, "__annotations__", {}))


def _event_payload(event: Event) -> dict[str, Any]:
    payload = dict(getattr(event, "_data", {}) or {})
    dumped = event.model_dump(mode="json")
    for key, value in dumped.items():
        if str(key).startswith("_"):
            continue
        payload[key] = value
    return payload


def _selected_inputs(events: list[Event], reads: Sequence[str]) -> dict[str, Any]:
    if len(events) == 1:
        payload = _event_payload(events[0])
        if not reads:
            return payload
        return {key: payload[key] for key in reads if key in payload}
    return {type(event).__name__: _event_payload(event) for event in events}


def _find_events(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Event]:
    found = [value for value in args if isinstance(value, Event)]
    found.extend(value for value in kwargs.values() if isinstance(value, Event))
    return found


def _candidate_types(hint: Any) -> list[type]:
    if hint is None:
        return []
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        found: list[type] = []
        for arg in get_args(hint):
            found.extend(_candidate_types(arg))
        return found
    if isinstance(hint, type):
        return [hint]
    return []


def _dump_result(result: Any) -> Any:
    if result is None:
        return None
    if not isinstance(result, Event):
        raise TypeError(
            "LlamaIndex steps must return an Event so the cached payload can be replayed"
        )
    return {"type": type(result).__name__, "data": _event_payload(result)}


def _restore_event(fn: Callable[..., Any], cached: Any) -> Any:
    if cached is None:
        return None
    if not isinstance(cached, dict) or "type" not in cached or "data" not in cached:
        raise TypeError("cached LlamaIndex step payload is missing its event envelope")
    hint = _resolved_annotations(fn).get("return")
    matches = [cls for cls in _candidate_types(hint) if cls.__name__ == cached["type"]]
    if not matches:
        raise TypeError(f"cannot rebuild cached event {cached['type']!r}")
    return matches[0](**cached["data"])


def _mirror_coroutine(
    func: Callable[..., Any],
    implementation: Callable[..., Any],
) -> Callable[..., Any]:
    """Build a coroutine whose real signature matches ``func``.

    The workflow runtime binds arguments from that signature and drops
    ``self`` on the bound method. A ``*args`` wrapper, or a ``__wrapped__``
    chain back to the unbound function, makes that bind fail.
    """

    parameters = list(inspect.signature(func).parameters.values())
    header: list[str] = []
    call: list[str] = []
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            header.append("*" + parameter.name)
            call.append("*" + parameter.name)
        elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
            header.append("**" + parameter.name)
            call.append("**" + parameter.name)
        else:
            header.append(parameter.name)
            call.append(f"{parameter.name}={parameter.name}")
    source = (
        "async def wrapped(" + ", ".join(header) + "):\n"
        "    return await __gs_impl__(" + ", ".join(call) + ")\n"
    )
    namespace = dict(func.__globals__)
    namespace["__gs_impl__"] = implementation
    local: dict[str, Any] = {}
    exec(source, namespace, local)  # noqa: S102 - signature must match the step
    wrapped = local["wrapped"]
    wrapped.__name__ = func.__name__
    wrapped.__qualname__ = func.__qualname__
    wrapped.__doc__ = func.__doc__
    wrapped.__module__ = func.__module__
    wrapped.__annotations__ = _resolved_annotations(func)
    return wrapped


class LlamaIndexAdapter(FrameworkAdapter):
    """Wraps Workflow ``@step`` methods."""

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
        bypass: Event | None = None,
    ) -> Callable[..., Any]:
        return self.wrap_step(
            node,
            node_id=node_id,
            upstream_ids=upstream_ids,
            reads=reads,
            estimated_tokens=estimated_tokens,
            estimated_cost_usd=estimated_cost_usd,
            is_synthesis=is_synthesis,
            skippable=skippable,
            bypass=bypass,
        )

    def wrap_step(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        node_id: str,
        upstream_ids: Sequence[str] = (),
        reads: Sequence[str] = (),
        estimated_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        is_synthesis: bool = False,
        skippable: bool = False,
        bypass: Event | None = None,
    ) -> Callable[..., Any]:
        """Decorate a step method. Use it directly under ``@step``."""

        def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            upstream = tuple(upstream_ids)
            channels = tuple(reads)

            async def implementation(*args: Any, **kwargs: Any) -> Any:
                events = _find_events(args, kwargs)
                if not events:
                    raise TypeError(f"step {node_id!r} was called without a workflow event")
                decision = self.consult(
                    node_id,
                    _selected_inputs(events, channels),
                    upstream,
                    estimated_tokens=estimated_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    is_synthesis=is_synthesis,
                    skippable=skippable,
                )
                if decision.action == StepAction.REPLAY_HIT:
                    return _restore_event(func, decision.cached_output)
                if decision.action == StepAction.PRUNE_SKIP:
                    if bypass is None:
                        raise TypeError(
                            f"step {node_id!r} was pruned and needs a bypass event"
                        )
                    return bypass
                budget_token = bind_budget_guard(self.engine.pending_guard(node_id))
                effect_token = bind_effect_guard(self.engine.pending_effect_guard(node_id))
                try:
                    result = await func(*args, **kwargs)
                except Exception:
                    self.engine.fail_step(node_id)
                    raise
                finally:
                    reset_effect_guard(effect_token)
                    reset_budget_guard(budget_token)
                self.commit(node_id, _dump_result(result))
                return result

            return _mirror_coroutine(func, implementation)

        if fn is not None:
            return decorate(fn)
        return decorate
