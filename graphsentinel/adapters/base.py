"""Adapter interface shared by LangGraph and LlamaIndex wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from graphsentinel.core.engine import SentinelEngine
from graphsentinel.core.models import StepDecision


class FrameworkAdapter(ABC):
    """Wraps one host framework's node call around ``SentinelEngine``.

    Subclasses extract the slice the node actually reads, call
    ``before_step``, and either return ``cached_output`` or run the node and
    call ``after_step``. Storage and the causal tracker stay inside the engine.
    """

    def __init__(self, engine: SentinelEngine) -> None:
        if not isinstance(engine, SentinelEngine):
            raise TypeError("engine must be a SentinelEngine")
        self.engine = engine

    @abstractmethod
    def wrap_node(
        self,
        node_id: str,
        node: Callable[..., Any],
        *,
        upstream_ids: Sequence[str] = (),
        reads: Sequence[str] = (),
    ) -> Callable[..., Any]:
        """Return a host callable that consults the engine around ``node``."""

    def consult(
        self,
        node_id: str,
        selected_inputs: Mapping[Any, Any],
        upstream_ids: Sequence[str] = (),
        *,
        estimated_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        is_synthesis: bool = False,
        skippable: bool = False,
    ) -> StepDecision:
        """Ask the engine whether this slice can be replayed or must be pruned."""

        return self.engine.before_step(
            node_id,
            selected_inputs,
            upstream_ids=upstream_ids,
            estimated_tokens=estimated_tokens,
            estimated_cost_usd=estimated_cost_usd,
            is_synthesis=is_synthesis,
            skippable=skippable,
        )

    def commit(self, node_id: str, output: Any) -> None:
        """Persist a real node output after ``EXECUTE``."""

        self.engine.after_step(node_id, output)
