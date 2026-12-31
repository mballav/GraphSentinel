"""Budget reserve protection, exhaustion, degradation, and settlement."""

from __future__ import annotations

import threading

import pytest

from graphsentinel import BudgetAction, BudgetPolicy, BudgetTracker


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _policy(**overrides: object) -> BudgetPolicy:
    values: dict[str, object] = {
        "max_tokens": 100,
        "max_cost_usd": 1.0,
        "max_latency_ms": 1000,
        "synthesis_reserve_tokens": 40,
        "synthesis_reserve_cost": 0.25,
        "degrade_at_ratio": 0.8,
        "allow_partial": False,
    }
    values.update(overrides)
    return BudgetPolicy(**values)  # type: ignore[arg-type]


def test_non_synthesis_cannot_spend_the_synthesis_reserve() -> None:
    tracker = BudgetTracker(_policy())

    first = tracker.reserve("retrieve", tokens=50, cost_usd=0.5, skippable=True)
    assert first.action is BudgetAction.RUN_NORMAL
    assert first.reserved_tokens == 50

    blocked = tracker.reserve("rank", tokens=20, cost_usd=0.1, skippable=True)
    assert blocked.action is BudgetAction.PRUNE_SKIP
    assert blocked.reserved_tokens == 0
    assert tracker.committed_tokens() == 50

    synthesis = tracker.reserve(
        "answer",
        tokens=20,
        cost_usd=0.1,
        is_synthesis=True,
    )
    assert synthesis.action is BudgetAction.RUN_NORMAL
    assert synthesis.reserved_tokens == 20
    assert tracker.committed_tokens() == 70


def test_budget_exhaustion_prunes_a_skippable_branch() -> None:
    tracker = BudgetTracker(_policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0))
    tracker.reserve("retrieve", tokens=100, cost_usd=1.0)
    tracker.record_usage("retrieve", tokens=100, cost_usd=1.0)

    assert tracker.degrade_level() == 2
    skipped = tracker.reserve("cite", tokens=10, cost_usd=0.05, skippable=True)
    assert skipped.action is BudgetAction.PRUNE_SKIP
    assert tracker.committed_tokens() == 100

    required = tracker.decide(tokens=10, cost_usd=0.05, skippable=False)
    assert required.action is BudgetAction.PRUNE_SKIP


def test_degradation_thresholds_follow_the_tightest_ratio() -> None:
    tracker = BudgetTracker(_policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0))
    assert tracker.degrade_level() == 0
    assert tracker.decide(tokens=10, cost_usd=0.05).action is BudgetAction.RUN_NORMAL

    tracker.reserve("a", tokens=79, cost_usd=0.1)
    tracker.record_usage("a", tokens=79, cost_usd=0.1)
    assert tracker.degrade_level() == 0

    tracker.reserve("b", tokens=1, cost_usd=0.1)
    tracker.record_usage("b", tokens=1, cost_usd=0.1)
    assert tracker.committed_tokens() == 80
    assert tracker.degrade_level() == 1
    degraded = tracker.decide(tokens=5, cost_usd=0.05)
    assert degraded.action is BudgetAction.RUN_DEGRADED
    assert degraded.degrade_level == 1

    tracker.reserve("c", tokens=20, cost_usd=0.1)
    tracker.record_usage("c", tokens=20, cost_usd=0.1)
    assert tracker.degrade_level() == 2
    assert tracker.decide(tokens=1, cost_usd=0.01, skippable=True).action is BudgetAction.PRUNE_SKIP


def test_settlement_releases_the_reservation_and_records_actual_usage() -> None:
    tracker = BudgetTracker(_policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0))
    held = tracker.reserve("retrieve", tokens=40, cost_usd=0.4)
    assert held.reserved_tokens == 40
    assert tracker.committed_tokens() == 40

    tracker.record_usage("retrieve", tokens=25, cost_usd=0.2)
    assert tracker.committed_tokens() == 25
    assert tracker.committed_cost_usd() == 0.2
    assert tracker.degrade_level() == 0

    with pytest.raises(ValueError, match="no outstanding reservation"):
        tracker.record_usage("retrieve", tokens=1, cost_usd=0.01)


def test_allow_partial_degrades_a_required_node_that_does_not_fit() -> None:
    tracker = BudgetTracker(
        _policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0, allow_partial=True)
    )
    tracker.reserve("retrieve", tokens=90, cost_usd=0.5)
    tracker.record_usage("retrieve", tokens=90, cost_usd=0.5)

    decision = tracker.reserve("answer", tokens=20, cost_usd=0.1, is_synthesis=True)
    assert decision.action is BudgetAction.RUN_DEGRADED
    assert decision.reserved_tokens == 10
    assert decision.reserved_cost_usd == 0.1
    assert tracker.committed_tokens() == 100


def test_deadline_prunes_skippable_work_and_degrades_required_work() -> None:
    clock = _Clock()
    tracker = BudgetTracker(
        _policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0, allow_partial=True),
        clock=clock,
    )
    clock.now = 1.0
    assert tracker.elapsed_ms() == 1000
    assert tracker.deadline_exceeded()
    assert tracker.degrade_level() == 2

    skipped = tracker.reserve("cite", tokens=5, cost_usd=0.01, skippable=True)
    assert skipped.action is BudgetAction.PRUNE_SKIP

    required = tracker.reserve("answer", tokens=5, cost_usd=0.01, is_synthesis=True)
    assert required.action is BudgetAction.RUN_DEGRADED
    assert required.degrade_level == 2
    assert required.reserved_tokens == 5


def test_concurrent_reservations_cannot_oversubscribe_the_budget() -> None:
    tracker = BudgetTracker(
        _policy(
            max_tokens=100,
            synthesis_reserve_tokens=0,
            synthesis_reserve_cost=0.0,
            allow_partial=False,
        )
    )
    outcomes: list[BudgetAction] = []
    barrier = threading.Barrier(2)

    def claim(node_id: str) -> None:
        barrier.wait()
        decision = tracker.reserve(node_id, tokens=60, cost_usd=0.1)
        outcomes.append(decision.action)

    threads = [
        threading.Thread(target=claim, args=("left",)),
        threading.Thread(target=claim, args=("right",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes.count(BudgetAction.RUN_NORMAL) == 1
    assert outcomes.count(BudgetAction.PRUNE_SKIP) == 1
    assert tracker.committed_tokens() == 60


def test_policy_rejects_a_reserve_larger_than_the_limit() -> None:
    with pytest.raises(ValueError, match="synthesis_reserve_tokens"):
        _policy(synthesis_reserve_tokens=101)


def test_release_drops_a_reservation_without_settling_usage() -> None:
    tracker = BudgetTracker(_policy(synthesis_reserve_tokens=0, synthesis_reserve_cost=0.0))
    tracker.reserve("retrieve", tokens=40, cost_usd=0.4)
    assert tracker.committed_tokens() == 40
    tracker.release("retrieve")
    assert tracker.committed_tokens() == 0
    again = tracker.reserve("retrieve", tokens=40, cost_usd=0.4)
    assert again.reserved_tokens == 40
