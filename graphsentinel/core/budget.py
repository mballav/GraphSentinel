"""Token, cost, and latency budget policy and run ledger.

Non-synthesis nodes may spend only the budget left after the synthesis
reserve. Synthesis nodes may spend the reserve. A skippable node is pruned
when the run has reached a limit or the node's estimate does not fit.
``allow_partial`` lets a required node run degraded when the full estimate
does not fit and time remains.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class BudgetAction(str, Enum):
    """What the caller should do with one node."""

    RUN_NORMAL = "RUN_NORMAL"
    RUN_DEGRADED = "RUN_DEGRADED"
    PRUNE_SKIP = "PRUNE_SKIP"


def _positive_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field_name} must be a positive finite number")
    return number


def _non_negative_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return number


def _token_count(value: object, field_name: str, *, positive: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    if not positive and value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """Run limits, the synthesis reserve, and the degradation threshold."""

    max_tokens: int
    max_cost_usd: float
    max_latency_ms: float
    synthesis_reserve_tokens: int = 0
    synthesis_reserve_cost: float = 0.0
    degrade_at_ratio: float = 0.8
    allow_partial: bool = True

    def __post_init__(self) -> None:
        _token_count(self.max_tokens, "max_tokens", positive=True)
        _positive_number(self.max_cost_usd, "max_cost_usd")
        _positive_number(self.max_latency_ms, "max_latency_ms")
        reserve_tokens = _token_count(
            self.synthesis_reserve_tokens,
            "synthesis_reserve_tokens",
            positive=False,
        )
        reserve_cost = _non_negative_number(self.synthesis_reserve_cost, "synthesis_reserve_cost")
        if reserve_tokens > self.max_tokens:
            raise ValueError("synthesis_reserve_tokens cannot exceed max_tokens")
        if reserve_cost > float(self.max_cost_usd):
            raise ValueError("synthesis_reserve_cost cannot exceed max_cost_usd")
        ratio = _positive_number(self.degrade_at_ratio, "degrade_at_ratio")
        if ratio > 1:
            raise ValueError("degrade_at_ratio must be less than or equal to 1")
        if not isinstance(self.allow_partial, bool):
            raise TypeError("allow_partial must be a bool")


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Admission result for one node, including any budget held for it."""

    action: BudgetAction
    degrade_level: int
    reserved_tokens: int = 0
    reserved_cost_usd: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        action = self.action if isinstance(self.action, BudgetAction) else BudgetAction(self.action)
        object.__setattr__(self, "action", action)
        if self.degrade_level not in (0, 1, 2):
            raise ValueError("degrade_level must be 0, 1, or 2")


@dataclass(frozen=True, slots=True)
class _Reservation:
    tokens: int
    cost_usd: float


class BudgetTracker:
    """Per-run ledger for reservations, settlement, and the wall-clock deadline."""

    def __init__(
        self,
        policy: BudgetPolicy,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(policy, BudgetPolicy):
            raise TypeError("policy must be a BudgetPolicy")
        self.policy = policy
        self._clock = clock or time.monotonic
        self._started_at = self._clock()
        self._lock = threading.Lock()
        self._settled_tokens = 0
        self._settled_cost = 0.0
        self._saved_tokens = 0
        self._saved_cost = 0.0
        self._reservations: dict[str, _Reservation] = {}

    def elapsed_ms(self) -> float:
        """Milliseconds since this tracker was created."""

        return (self._clock() - self._started_at) * 1000.0

    def deadline_exceeded(self) -> bool:
        """Return whether the run has used up ``max_latency_ms``."""

        return self.elapsed_ms() >= self.policy.max_latency_ms

    def degrade_level(self) -> int:
        """Return 0 below the threshold, 1 when tight, and 2 when a limit is reached."""

        with self._lock:
            return self._degrade_level_locked()

    def committed_tokens(self) -> int:
        """Settled tokens plus tokens held by outstanding reservations."""

        with self._lock:
            return self._committed_tokens_locked()

    def committed_cost_usd(self) -> float:
        """Settled cost plus cost held by outstanding reservations."""

        with self._lock:
            return self._committed_cost_locked()

    def saved_tokens(self) -> int:
        """Tokens attributed to replayed work and not charged again."""

        with self._lock:
            return self._saved_tokens

    def saved_cost_usd(self) -> float:
        """Cost attributed to replayed work and not charged again."""

        with self._lock:
            return self._saved_cost

    def note_replay(self, *, tokens: int, cost_usd: float) -> None:
        """Record historical usage skipped by a replay without charging it."""

        self._check_estimate(tokens, cost_usd, allow_zero=True)
        with self._lock:
            self._saved_tokens += tokens
            self._saved_cost += cost_usd

    def decide(
        self,
        *,
        tokens: int,
        cost_usd: float,
        is_synthesis: bool = False,
        skippable: bool = False,
    ) -> BudgetDecision:
        """Return the action for an estimate without holding budget."""

        self._check_estimate(tokens, cost_usd)
        with self._lock:
            return self._decide_locked(tokens, cost_usd, is_synthesis, skippable)

    def reserve(
        self,
        node_id: str,
        *,
        tokens: int,
        cost_usd: float,
        is_synthesis: bool = False,
        skippable: bool = False,
    ) -> BudgetDecision:
        """Atomically decide and, unless the node is pruned, hold the grant.

        A second reservation for the same ``node_id`` is rejected until
        ``record_usage`` settles the first one.
        """

        if not isinstance(node_id, str) or node_id == "":
            raise ValueError("node_id must be a non-empty string")
        self._check_estimate(tokens, cost_usd)
        with self._lock:
            if node_id in self._reservations:
                raise ValueError(f"node {node_id!r} already has an outstanding reservation")
            decision = self._decide_locked(tokens, cost_usd, is_synthesis, skippable)
            if decision.action is BudgetAction.PRUNE_SKIP:
                return decision
            grant_tokens, grant_cost = self._grant_locked(
                tokens,
                cost_usd,
                is_synthesis,
                decision.action,
            )
            self._reservations[node_id] = _Reservation(grant_tokens, grant_cost)
            return BudgetDecision(
                action=decision.action,
                degrade_level=decision.degrade_level,
                reserved_tokens=grant_tokens,
                reserved_cost_usd=grant_cost,
                reason=decision.reason,
            )

    def record_usage(self, node_id: str, *, tokens: int, cost_usd: float) -> None:
        """Settle a reservation with the usage the node actually consumed.

        The held estimate is released and the actual tokens and cost are added
        to the settled totals. Actual usage may exceed the reservation.
        """

        if not isinstance(node_id, str) or node_id == "":
            raise ValueError("node_id must be a non-empty string")
        self._check_estimate(tokens, cost_usd, allow_zero=True)
        with self._lock:
            if node_id not in self._reservations:
                raise ValueError(f"node {node_id!r} has no outstanding reservation")
            del self._reservations[node_id]
            self._settled_tokens += tokens
            self._settled_cost += cost_usd

    def release(self, node_id: str) -> None:
        """Drop a reservation without adding settled usage.

        Use this when a node fails before ``after_step``. A later retry can
        reserve the same ``node_id`` again.
        """

        if not isinstance(node_id, str) or node_id == "":
            raise ValueError("node_id must be a non-empty string")
        with self._lock:
            if node_id not in self._reservations:
                raise ValueError(f"node {node_id!r} has no outstanding reservation")
            del self._reservations[node_id]

    def _check_estimate(self, tokens: int, cost_usd: float, *, allow_zero: bool = False) -> None:
        _token_count(tokens, "tokens", positive=not allow_zero)
        if allow_zero:
            _non_negative_number(cost_usd, "cost_usd")
        else:
            _positive_number(cost_usd, "cost_usd")

    def _committed_tokens_locked(self) -> int:
        held = sum(item.tokens for item in self._reservations.values())
        return self._settled_tokens + held

    def _committed_cost_locked(self) -> float:
        held = sum(item.cost_usd for item in self._reservations.values())
        return self._settled_cost + held

    def _degrade_level_locked(self) -> int:
        policy = self.policy
        ratio = max(
            self._committed_tokens_locked() / policy.max_tokens,
            self._committed_cost_locked() / policy.max_cost_usd,
            self.elapsed_ms() / policy.max_latency_ms,
        )
        if ratio >= 1.0:
            return 2
        if ratio >= policy.degrade_at_ratio:
            return 1
        return 0

    def _spendable_locked(self, is_synthesis: bool) -> tuple[int, float]:
        policy = self.policy
        if is_synthesis:
            return policy.max_tokens, float(policy.max_cost_usd)
        return (
            policy.max_tokens - policy.synthesis_reserve_tokens,
            float(policy.max_cost_usd) - float(policy.synthesis_reserve_cost),
        )

    def _fits_budget_locked(self, tokens: int, cost_usd: float, is_synthesis: bool) -> bool:
        token_cap, cost_cap = self._spendable_locked(is_synthesis)
        return (
            self._committed_tokens_locked() + tokens <= token_cap
            and self._committed_cost_locked() + cost_usd <= cost_cap
        )

    def _fits_locked(self, tokens: int, cost_usd: float, is_synthesis: bool) -> bool:
        if self.deadline_exceeded():
            return False
        return self._fits_budget_locked(tokens, cost_usd, is_synthesis)

    def _decide_locked(
        self,
        tokens: int,
        cost_usd: float,
        is_synthesis: bool,
        skippable: bool,
    ) -> BudgetDecision:
        level = self._degrade_level_locked()
        deadline = self.deadline_exceeded()
        budget_fits = self._fits_budget_locked(tokens, cost_usd, is_synthesis)
        fits = budget_fits and not deadline
        if skippable and (level == 2 or not fits):
            return BudgetDecision(
                action=BudgetAction.PRUNE_SKIP,
                degrade_level=level,
                reason="skippable branch cannot run within the remaining budget",
            )
        if is_synthesis and deadline:
            if budget_fits or self.policy.allow_partial:
                return BudgetDecision(
                    action=BudgetAction.RUN_DEGRADED,
                    degrade_level=2,
                    reason="deadline passed; synthesis still runs on its reserve",
                )
            return BudgetDecision(
                action=BudgetAction.PRUNE_SKIP,
                degrade_level=level,
                reason="synthesis estimate does not fit the remaining budget",
            )
        if not fits:
            if self.policy.allow_partial and not deadline:
                return BudgetDecision(
                    action=BudgetAction.RUN_DEGRADED,
                    degrade_level=max(level, 1),
                    reason="estimate does not fit; running with the remaining budget",
                )
            return BudgetDecision(
                action=BudgetAction.PRUNE_SKIP,
                degrade_level=level,
                reason="estimate does not fit the remaining budget",
            )
        if level >= 1:
            return BudgetDecision(
                action=BudgetAction.RUN_DEGRADED,
                degrade_level=level,
                reason="budget is at or past the degradation threshold",
            )
        return BudgetDecision(
            action=BudgetAction.RUN_NORMAL,
            degrade_level=0,
            reason="estimate fits and the budget is below the degradation threshold",
        )

    def _grant_locked(
        self,
        tokens: int,
        cost_usd: float,
        is_synthesis: bool,
        action: BudgetAction,
    ) -> tuple[int, float]:
        if action is BudgetAction.RUN_NORMAL or self._fits_budget_locked(
            tokens, cost_usd, is_synthesis
        ):
            return tokens, cost_usd
        token_cap, cost_cap = self._spendable_locked(is_synthesis)
        grant_tokens = min(tokens, max(0, token_cap - self._committed_tokens_locked()))
        grant_cost = min(cost_usd, max(0.0, cost_cap - self._committed_cost_locked()))
        return grant_tokens, grant_cost
