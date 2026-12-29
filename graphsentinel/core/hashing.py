"""Canonical input hashing and causal subgraph invalidation.

A node execution is treated as a pure function of four values:

* ``node_id``
* ``selected_inputs`` — the upstream slice the node actually reads
* ``config_version`` — prompt, model, or other config generation
* ``context_pins`` — extra identity such as graph id, template, or corpus version

``compute_input_hash`` folds those into one SHA-256 hex digest. Mappings are
order-independent at every depth, including maps whose keys are integers, as
in a LangGraph ``dict[int, ...]`` channel. The integer ``1`` and the string
``"1"`` stay distinct. Sequences keep their order, so dropping or reordering
an upstream slice changes the digest.

``CausalGraphTracker`` stores upstream -> downstream edges per ``run_id``.
When a node's input hash changes, or a caller invalidates a node outright,
the tracker returns that node's transitive downstream set (including itself)
and remembers those nodes as dirty. Adapters decide which slice to pass in.
This module does not import a graph framework.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Iterable, Mapping
from typing import Any

INPUT_HASH_DOMAIN = "graphsentinel.input.v2"


class CanonicalizationError(TypeError):
    """Raised when a value cannot be encoded as canonical JSON."""


def _encode_key(key: Any) -> str:
    """Encode a mapping key so different Python types cannot collide.

    JSON object names are strings, so the wire form carries a type tag.
    ``1``, ``"1"``, and ``1.5`` encode as ``i:1``, ``s:1``, and ``f:1.5``.
    Bool and integral float keys join the integer tag because Python dict
    equality treats ``True``, ``1``, and ``1.0`` as the same key.
    """

    if isinstance(key, str):
        return "s:" + key
    if isinstance(key, bool):
        return f"i:{int(key)}"
    if isinstance(key, int):
        return f"i:{key}"
    if isinstance(key, float):
        if not math.isfinite(key):
            raise CanonicalizationError("non-finite floats are not canonical JSON")
        if key == 0.0:
            return "i:0"
        if key.is_integer():
            try:
                as_int = int(key)
            except OverflowError:
                as_int = None
            if as_int is not None and float(as_int) == key:
                return f"i:{as_int}"
        return "f:" + json.dumps(key, allow_nan=False)
    if key is None:
        return "n:"
    if isinstance(key, tuple):
        return "t:" + canonical_json(key)
    raise CanonicalizationError(f"unsupported mapping key type {type(key).__name__}")


def _decode_key(encoded: str) -> Any:
    kind, separator, rest = encoded.partition(":")
    if separator != ":":
        raise CanonicalizationError(f"invalid encoded mapping key: {encoded!r}")
    if kind == "s":
        return rest
    if kind == "i":
        try:
            return int(rest)
        except ValueError as exc:
            raise CanonicalizationError(f"invalid integer mapping key: {encoded!r}") from exc
    if kind == "f":
        try:
            number = json.loads(rest)
        except json.JSONDecodeError as exc:
            raise CanonicalizationError(f"invalid float mapping key: {encoded!r}") from exc
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise CanonicalizationError(f"invalid float mapping key: {encoded!r}")
        return float(number)
    if kind == "n":
        if rest != "":
            raise CanonicalizationError(f"invalid null mapping key: {encoded!r}")
        return None
    if kind == "t":
        try:
            loaded = json.loads(rest)
        except json.JSONDecodeError as exc:
            raise CanonicalizationError(f"invalid tuple mapping key: {encoded!r}") from exc
        if not isinstance(loaded, list):
            raise CanonicalizationError(f"invalid tuple mapping key: {encoded!r}")
        return tuple(from_jsonable(loaded))
    raise CanonicalizationError(f"invalid encoded mapping key: {encoded!r}")


def _normalize(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError("non-finite floats are not canonical JSON")
        if value == 0.0:
            return 0.0
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            normalized[_encode_key(key)] = _normalize(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    raise CanonicalizationError(
        f"unsupported type {type(value).__name__}; pass JSON-compatible values"
    )


def canonical_json(value: Any) -> str:
    """Serialize ``value`` to deterministic JSON.

    Object keys are sorted at every depth. Each key is tagged with its type,
    so ``{1: "a"}`` and ``{"1": "a"}`` differ. Lists and tuples keep their
    order and share an encoding, so a sequence still matches after a JSON
    round-trip. Output is UTF-8 with no insignificant whitespace.
    """

    try:
        return json.dumps(
            _normalize(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except CanonicalizationError:
        raise
    except (TypeError, ValueError) as exc:
        raise CanonicalizationError(str(exc)) from exc


def to_jsonable(value: Any) -> Any:
    """Return a deep copy of ``value`` in the tagged-key JSON wire form.

    Integer keys appear as strings such as ``i:1``. ``from_jsonable`` restores
    the Python key types.
    """

    return json.loads(canonical_json(value))


def from_jsonable(value: Any) -> Any:
    """Restore mapping key types produced by ``to_jsonable``."""

    if isinstance(value, list):
        return [from_jsonable(item) for item in value]
    if isinstance(value, dict):
        restored: dict[Any, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError(
                    f"encoded mapping keys must be strings, got {type(key).__name__}"
                )
            restored[_decode_key(key)] = from_jsonable(item)
        return restored
    return value


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def compute_input_hash(
    node_id: str,
    selected_inputs: Mapping[Any, Any],
    config_version: str,
    context_pins: Mapping[Any, Any] | None = None,
) -> str:
    """Hash the values that decide whether a node can be replayed from cache.

    ``context_pins`` defaults to an empty mapping, so omitting it matches an
    explicit ``{}``. Put the graph id in the pins when the same ``node_id``
    is reused by more than one graph. The digest is a lowercase SHA-256 hex
    string of the domain-separated canonical JSON preimage.
    """

    _require_text(node_id, "node_id")
    if not isinstance(selected_inputs, Mapping):
        raise TypeError("selected_inputs must be a mapping")
    if not isinstance(config_version, str):
        raise TypeError("config_version must be a string")
    if context_pins is None:
        pins: Mapping[Any, Any] = {}
    elif isinstance(context_pins, Mapping):
        pins = context_pins
    else:
        raise TypeError("context_pins must be a mapping or None")

    preimage = canonical_json(
        {
            "domain": INPUT_HASH_DOMAIN,
            "material": {
                "node_id": node_id,
                "selected_inputs": dict(selected_inputs),
                "config_version": config_version,
                "context_pins": dict(pins),
            },
        }
    )
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


class CausalGraphTracker:
    """Per-run upstream -> downstream edges and the dirty transitive cone.

    The first hash observed for a node is the baseline and does not mark
    anything dirty. A later, different hash marks that node and every node
    reachable through recorded edges. ``invalidate`` does the same without
    waiting for a hash change, which covers external edits that the input
    hash cannot see. Runs do not share edges or hashes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._downstream: dict[str, dict[str, set[str]]] = {}
        self._upstream: dict[str, dict[str, set[str]]] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self._dirty: dict[str, set[str]] = {}

    def record_edge(self, run_id: str, upstream: str, downstream: str) -> None:
        """Record that ``downstream`` reads ``upstream`` in ``run_id``.

        Recording the same edge twice is a no-op. A node cannot depend on
        itself; cycles between distinct nodes are kept and walked safely.
        """

        _require_text(run_id, "run_id")
        _require_text(upstream, "upstream")
        _require_text(downstream, "downstream")
        if upstream == downstream:
            raise ValueError("a node cannot depend on itself")
        with self._lock:
            self._downstream.setdefault(run_id, {}).setdefault(upstream, set()).add(downstream)
            self._upstream.setdefault(run_id, {}).setdefault(downstream, set()).add(upstream)

    def set_upstream(
        self,
        run_id: str,
        downstream: str,
        upstream_ids: Iterable[str],
    ) -> None:
        """Replace the upstream set for ``downstream``.

        Use this when a node's selected slice drops or swaps dependencies.
        Stale edges are removed so they no longer pull this node into another
        branch's dirty set.
        """

        _require_text(run_id, "run_id")
        _require_text(downstream, "downstream")
        if isinstance(upstream_ids, str):
            raise TypeError("upstream_ids must be an iterable of node ids, not a string")
        new_upstream = set(upstream_ids)
        for node_id in new_upstream:
            _require_text(node_id, "upstream_ids")
        if downstream in new_upstream:
            raise ValueError("a node cannot depend on itself")
        with self._lock:
            upstream_map = self._upstream.setdefault(run_id, {})
            downstream_map = self._downstream.setdefault(run_id, {})
            previous = upstream_map.get(downstream, set())
            for node_id in previous - new_upstream:
                children = downstream_map.get(node_id)
                if children is None:
                    continue
                children.discard(downstream)
                if not children:
                    downstream_map.pop(node_id, None)
            for node_id in new_upstream:
                downstream_map.setdefault(node_id, set()).add(downstream)
            if new_upstream:
                upstream_map[downstream] = set(new_upstream)
            else:
                upstream_map.pop(downstream, None)

    def observe_input_hash(self, run_id: str, node_id: str, input_hash: str) -> frozenset[str]:
        """Store ``input_hash`` and, if it changed, dirty the transitive cone.

        Returns the nodes marked dirty by this observation, including
        ``node_id``. The first observation and an unchanged hash return an
        empty set. Nodes already marked dirty stay dirty until ``clear_dirty``.
        """

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        _require_text(input_hash, "input_hash")
        with self._lock:
            recorded = self._hashes.setdefault(run_id, {})
            previous = recorded.get(node_id)
            recorded[node_id] = input_hash
            if previous is None or previous == input_hash:
                return frozenset()
            return frozenset(self._mark_dirty_locked(run_id, node_id))

    def seed_input_hash(self, run_id: str, node_id: str, input_hash: str) -> None:
        """Record a hash loaded from storage without marking nodes dirty.

        Seeding the same hash again is a no-op. Seeding a different hash
        raises, so a hydrate path cannot hide a change that should invalidate
        downstream nodes. Call ``observe_input_hash`` for that case.
        """

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        _require_text(input_hash, "input_hash")
        with self._lock:
            recorded = self._hashes.setdefault(run_id, {})
            previous = recorded.get(node_id)
            if previous is None:
                recorded[node_id] = input_hash
                return
            if previous != input_hash:
                raise ValueError(
                    f"node {node_id!r} in run {run_id!r} already has input hash "
                    f"{previous!r}; call observe_input_hash to invalidate downstream nodes"
                )

    def invalidate(self, run_id: str, node_id: str) -> frozenset[str]:
        """Dirty ``node_id`` and every transitive downstream node.

        Returns that set. Explicit invalidation does not require the input
        hash to change.
        """

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return frozenset(self._mark_dirty_locked(run_id, node_id))

    def dirty_nodes(self, run_id: str) -> frozenset[str]:
        """Return every node currently dirty in ``run_id``."""

        _require_text(run_id, "run_id")
        with self._lock:
            return frozenset(self._dirty.get(run_id, ()))

    def is_dirty(self, run_id: str, node_id: str) -> bool:
        """Return whether ``node_id`` is in the run's dirty set."""

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return node_id in self._dirty.get(run_id, ())

    def clear_dirty(self, run_id: str, node_ids: Iterable[str] | None = None) -> None:
        """Drop nodes from the dirty set after they have been recomputed.

        ``node_ids`` of ``None`` clears the whole run. Passing a string is
        rejected so a node id is not iterated character by character.
        """

        _require_text(run_id, "run_id")
        if node_ids is None:
            selected: tuple[str, ...] | None = None
        else:
            if isinstance(node_ids, str):
                raise TypeError("node_ids must be an iterable of node ids, not a string")
            selected = tuple(node_ids)
            for node_id in selected:
                _require_text(node_id, "node_ids")
        with self._lock:
            if selected is None:
                self._dirty.pop(run_id, None)
                return
            current = self._dirty.get(run_id)
            if not current:
                return
            current.difference_update(selected)
            if not current:
                self._dirty.pop(run_id, None)

    def last_input_hash(self, run_id: str, node_id: str) -> str | None:
        """Return the hash last seeded or observed for ``node_id``."""

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return self._hashes.get(run_id, {}).get(node_id)

    def upstream_of(self, run_id: str, node_id: str) -> frozenset[str]:
        """Return the direct upstream nodes recorded for ``node_id``."""

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return frozenset(self._upstream.get(run_id, {}).get(node_id, ()))

    def downstream_of(self, run_id: str, node_id: str) -> frozenset[str]:
        """Return the direct downstream nodes recorded for ``node_id``."""

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return frozenset(self._downstream.get(run_id, {}).get(node_id, ()))

    def transitive_downstream(self, run_id: str, node_id: str) -> frozenset[str]:
        """Return ``node_id`` plus every node that transitively depends on it.

        This does not change the dirty set.
        """

        _require_text(run_id, "run_id")
        _require_text(node_id, "node_id")
        with self._lock:
            return frozenset(self._closure_locked(run_id, node_id))

    def _mark_dirty_locked(self, run_id: str, node_id: str) -> set[str]:
        affected = self._closure_locked(run_id, node_id)
        self._dirty.setdefault(run_id, set()).update(affected)
        return affected

    def _closure_locked(self, run_id: str, node_id: str) -> set[str]:
        affected: set[str] = set()
        stack = [node_id]
        edges = self._downstream.get(run_id, {})
        while stack:
            current = stack.pop()
            if current in affected:
                continue
            affected.add(current)
            stack.extend(edges.get(current, ()))
        return affected
