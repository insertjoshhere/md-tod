"""
Unit tests for agent_memory.scorer.

Covers:
- apply_hard_gates: partition invariant, each gate, absent-slot passthrough
- score_item: score == breakdown sum, each dimension, slot cap, step match
- build_reasons / build_why_included
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from agent_memory.models import (
    DEFAULT_POLICY,
    MemoryItem,
    MemoryType,
    RoutingSignals,
    ScoreBreakdown,
    SlotCondition,
    ScoringPolicy,
)
from agent_memory.scorer import (
    apply_hard_gates,
    build_reasons,
    build_why_included,
    score_item,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _item(memory_id: str, **kwargs) -> MemoryItem:
    """Build a MemoryItem with sensible defaults."""
    defaults = dict(
        memory_type=MemoryType.FACT,
        summary="test summary",
        payload={},
        domain=None,
        intents=[],
        tags=[],
        slot_conditions={},
        provides=[],
        requires=[],
        confidence=0.9,
        pinned=False,
        priority=0,
        version=1,
        superseded_by=None,
        last_accessed_at=None,
        access_count=0,
        expires_at=None,
        ttl_seconds=None,
    )
    defaults.update(kwargs)
    return MemoryItem(memory_id=memory_id, **defaults)


def _signals(**kwargs) -> RoutingSignals:
    """Build RoutingSignals with sensible defaults."""
    defaults = dict(
        user_id="u1",
        session_id="s1",
        message="hello",
        domain_candidates=[("billing", 0.9)],
        intent_candidates=[("check_balance", 0.8)],
        slot_candidates={"account_type": "premium"},
        active_request_id=None,
    )
    defaults.update(kwargs)
    return RoutingSignals(**defaults)


def _breakdown_sum(bd: ScoreBreakdown) -> float:
    return (
        bd.domain_score
        + bd.intent_score
        + bd.slot_score
        + bd.step_match_score
        + bd.confidence_score
        + bd.recency_score
        + bd.pinned_score
        + bd.superseded_penalty
    )


# ---------------------------------------------------------------------------
# apply_hard_gates — partition invariant
# ---------------------------------------------------------------------------

class TestApplyHardGatesPartition:
    def test_empty_list(self):
        passed, rejected = apply_hard_gates([], _signals(), DEFAULT_POLICY)
        assert passed == []
        assert rejected == []

    def test_all_pass(self):
        items = [_item("i1"), _item("i2"), _item("i3")]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) + len(rejected) == len(items)
        assert len(passed) == 3

    def test_partition_invariant_mixed(self):
        past = (datetime.utcnow() - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        items = [
            _item("i1"),
            _item("i2", superseded_by="i3"),
            _item("i3", expires_at=past),
        ]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) + len(rejected) == len(items)


# ---------------------------------------------------------------------------
# apply_hard_gates — Gate 1: SUPERSEDED
# ---------------------------------------------------------------------------

class TestGateSuperseded:
    def test_rejects_superseded_item(self):
        items = [_item("i1", superseded_by="i2")]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 0
        assert len(rejected) == 1
        assert rejected[0].reason_code == "SUPERSEDED"
        assert rejected[0].memory_id == "i1"

    def test_passes_non_superseded(self):
        items = [_item("i1", superseded_by=None)]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 1
        assert len(rejected) == 0

    def test_gate_disabled_passes_superseded(self):
        policy = ScoringPolicy(
            weights=DEFAULT_POLICY.weights,
            quotas=DEFAULT_POLICY.quotas,
            preference_groups=DEFAULT_POLICY.preference_groups,
            token_budget=DEFAULT_POLICY.token_budget,
            hard_gate_superseded=False,
            hard_gate_slot_condition=False,
            hard_gate_ttl_expired=False,
            min_score_threshold=0.0,
        )
        items = [_item("i1", superseded_by="i2")]
        passed, rejected = apply_hard_gates(items, _signals(), policy)
        assert len(passed) == 1
        assert len(rejected) == 0


# ---------------------------------------------------------------------------
# apply_hard_gates — Gate 2: SLOT_CONDITION
# ---------------------------------------------------------------------------

class TestGateSlotCondition:
    def test_rejects_when_condition_fails(self):
        # account_type is "premium" in signals; condition requires "basic"
        cond = SlotCondition(operator="in", values=["basic"])
        items = [_item("i1", slot_conditions={"account_type": cond})]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(rejected) == 1
        assert rejected[0].reason_code == "SLOT_CONDITION"

    def test_passes_when_condition_satisfied(self):
        cond = SlotCondition(operator="in", values=["premium"])
        items = [_item("i1", slot_conditions={"account_type": cond})]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 1
        assert len(rejected) == 0

    def test_absent_slot_passes(self):
        """Slot absent from resolved_slots → satisfied_by(None) → True."""
        cond = SlotCondition(operator="in", values=["premium"])
        items = [_item("i1", slot_conditions={"unknown_slot": cond})]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 1
        assert len(rejected) == 0

    def test_not_in_condition_rejects(self):
        # account_type is "premium"; condition says not_in ["premium"] → fails
        cond = SlotCondition(operator="not_in", values=["premium"])
        items = [_item("i1", slot_conditions={"account_type": cond})]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(rejected) == 1
        assert rejected[0].reason_code == "SLOT_CONDITION"

    def test_gate_disabled_passes_failing_condition(self):
        policy = ScoringPolicy(
            weights=DEFAULT_POLICY.weights,
            quotas=DEFAULT_POLICY.quotas,
            preference_groups=DEFAULT_POLICY.preference_groups,
            token_budget=DEFAULT_POLICY.token_budget,
            hard_gate_superseded=False,
            hard_gate_slot_condition=False,
            hard_gate_ttl_expired=False,
            min_score_threshold=0.0,
        )
        cond = SlotCondition(operator="in", values=["basic"])
        items = [_item("i1", slot_conditions={"account_type": cond})]
        passed, rejected = apply_hard_gates(items, _signals(), policy)
        assert len(passed) == 1


# ---------------------------------------------------------------------------
# apply_hard_gates — Gate 3: TTL_EXPIRED
# ---------------------------------------------------------------------------

class TestGateTTLExpired:
    def test_rejects_expired_item(self):
        past = (datetime.utcnow() - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        items = [_item("i1", expires_at=past)]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(rejected) == 1
        assert rejected[0].reason_code == "TTL_EXPIRED"

    def test_passes_future_expiry(self):
        future = (datetime.utcnow() + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        items = [_item("i1", expires_at=future)]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 1
        assert len(rejected) == 0

    def test_passes_no_expiry(self):
        items = [_item("i1", expires_at=None)]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY)
        assert len(passed) == 1

    def test_custom_now_utc(self):
        """Passing an explicit now_utc allows deterministic testing."""
        ts = "2024-06-01T12:00:00Z"
        now = datetime(2024, 6, 1, 13, 0, 0)  # 1 hour after ts
        items = [_item("i1", expires_at=ts)]
        passed, rejected = apply_hard_gates(items, _signals(), DEFAULT_POLICY, now_utc=now)
        assert len(rejected) == 1
        assert rejected[0].reason_code == "TTL_EXPIRED"

    def test_gate_disabled_passes_expired(self):
        policy = ScoringPolicy(
            weights=DEFAULT_POLICY.weights,
            quotas=DEFAULT_POLICY.quotas,
            preference_groups=DEFAULT_POLICY.preference_groups,
            token_budget=DEFAULT_POLICY.token_budget,
            hard_gate_superseded=False,
            hard_gate_slot_condition=False,
            hard_gate_ttl_expired=False,
            min_score_threshold=0.0,
        )
        past = (datetime.utcnow() - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        items = [_item("i1", expires_at=past)]
        passed, rejected = apply_hard_gates(items, _signals(), policy)
        assert len(passed) == 1


# ---------------------------------------------------------------------------
# score_item — score == breakdown sum
# ---------------------------------------------------------------------------

class TestScoreDecomposition:
    def test_score_equals_breakdown_sum_no_signals(self):
        item = _item("i1", confidence=0.0)
        sig = _signals(domain_candidates=[], intent_candidates=[], slot_candidates={})
        si = score_item(item, sig, DEFAULT_POLICY)
        assert abs(si.score - _breakdown_sum(si.breakdown)) < 1e-9

    def test_score_equals_breakdown_sum_full_signals(self):
        item = _item(
            "i1",
            domain="billing",
            intents=["check_balance"],
            tags=["premium"],
            confidence=0.9,
            pinned=True,
        )
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert abs(si.score - _breakdown_sum(si.breakdown)) < 1e-9

    def test_score_equals_breakdown_sum_turn_item(self):
        item = _item("t1", memory_type=MemoryType.TURN, confidence=0.6)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert abs(si.score - _breakdown_sum(si.breakdown)) < 1e-9


# ---------------------------------------------------------------------------
# score_item — individual dimensions
# ---------------------------------------------------------------------------

class TestScoreDimensions:
    def test_domain_exact_match(self):
        item = _item("i1", domain="billing", confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.domain_score == DEFAULT_POLICY.weights["domain_exact"]

    def test_domain_partial_match(self):
        # item.domain "bill" is a substring of signals.top_domain "billing"
        item = _item("i1", domain="bill", confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.domain_score == DEFAULT_POLICY.weights["domain_partial"]

    def test_domain_no_match(self):
        item = _item("i1", domain="shipping", confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.domain_score == 0.0

    def test_domain_none_no_score(self):
        item = _item("i1", domain=None, confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.domain_score == 0.0

    def test_intent_match(self):
        item = _item("i1", intents=["check_balance"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.intent_score == DEFAULT_POLICY.weights["intent"]

    def test_intent_no_match(self):
        item = _item("i1", intents=["pay_bill"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.intent_score == 0.0

    def test_slot_match_via_tags(self):
        # slot_candidates has account_type=premium; item.tags has "premium"
        item = _item("i1", tags=["premium"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.slot_score == DEFAULT_POLICY.weights["slot_per_match"]

    def test_slot_match_via_provides(self):
        # slot_candidates has account_type=premium; item.provides has "account_type"
        item = _item("i1", provides=["account_type"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY)
        assert si.breakdown.slot_score == DEFAULT_POLICY.weights["slot_per_match"]

    def test_slot_cap_enforced(self):
        sig = _signals(
            slot_candidates={"s1": "v1", "s2": "v2", "s3": "v3", "s4": "v4"},
            domain_candidates=[],
            intent_candidates=[],
        )
        item = _item("i1", tags=["v1", "v2", "v3", "v4"], confidence=0.0)
        si = score_item(item, sig, DEFAULT_POLICY)
        cap = DEFAULT_POLICY.weights["slot_per_match"] * int(DEFAULT_POLICY.weights["slot_cap"])
        assert si.breakdown.slot_score <= cap
        assert si.breakdown.slot_score == cap  # exactly 3 matches

    def test_step_match(self):
        item = _item("i1", provides=["verify_identity"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY, current_step_requires=["verify_identity"])
        assert si.breakdown.step_match_score == DEFAULT_POLICY.weights["step_match"]

    def test_step_match_only_once(self):
        """Only one step-match bonus even if multiple reqs match."""
        item = _item("i1", provides=["a", "b"], confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY, current_step_requires=["a", "b"])
        assert si.breakdown.step_match_score == DEFAULT_POLICY.weights["step_match"]

    def test_step_match_none(self):
        item = _item("i1", confidence=0.0)
        si = score_item(item, _signals(), DEFAULT_POLICY, current_step_requires=None)
        assert si.breakdown.step_match_score == 0.0

    def test_confidence_high(self):
        item = _item("i1", confidence=0.8)
        si = score_item(item, _signals(domain_candidates=[], intent_candidates=[], slot_candidates={}), DEFAULT_POLICY)
        assert si.breakdown.confidence_score == DEFAULT_POLICY.weights["confidence_high"]

    def test_confidence_mid(self):
        item = _item("i1", confidence=0.5)
        si = score_item(item, _signals(domain_candidates=[], intent_candidates=[], slot_candidates={}), DEFAULT_POLICY)
        assert si.breakdown.confidence_score == DEFAULT_POLICY.weights["confidence_mid"]

    def test_confidence_low(self):
        item = _item("i1", confidence=0.3)
        si = score_item(item, _signals(domain_candidates=[], intent_candidates=[], slot_candidates={}), DEFAULT_POLICY)
        assert si.breakdown.confidence_score == 0.0

    def test_recency_turn_only(self):
        item_turn = _item("t1", memory_type=MemoryType.TURN, confidence=0.0)
        item_fact = _item("f1", memory_type=MemoryType.FACT, confidence=0.0)
        sig = _signals(domain_candidates=[], intent_candidates=[], slot_candidates={})
        si_turn = score_item(item_turn, sig, DEFAULT_POLICY)
        si_fact = score_item(item_fact, sig, DEFAULT_POLICY)
        assert si_turn.breakdown.recency_score == DEFAULT_POLICY.weights["recency"]
        assert si_fact.breakdown.recency_score == 0.0

    def test_pinned_bonus(self):
        item = _item("i1", pinned=True, confidence=0.0)
        si = score_item(item, _signals(domain_candidates=[], intent_candidates=[], slot_candidates={}), DEFAULT_POLICY)
        assert si.breakdown.pinned_score == DEFAULT_POLICY.weights["pinned"]

    def test_superseded_penalty_in_score(self):
        """Soft penalty: item passed hard gate but still has superseded_by set."""
        item = _item("i1", superseded_by="i2", confidence=0.0)
        si = score_item(item, _signals(domain_candidates=[], intent_candidates=[], slot_candidates={}), DEFAULT_POLICY)
        assert si.breakdown.superseded_penalty == DEFAULT_POLICY.weights["superseded_penalty"]
        assert si.breakdown.superseded_penalty < 0

    def test_missing_weight_raises_key_error(self):
        from dataclasses import replace
        bad_policy = ScoringPolicy(
            weights={},  # empty — all keys missing
            quotas=DEFAULT_POLICY.quotas,
            preference_groups=DEFAULT_POLICY.preference_groups,
            token_budget=DEFAULT_POLICY.token_budget,
            hard_gate_superseded=False,
            hard_gate_slot_condition=False,
            hard_gate_ttl_expired=False,
            min_score_threshold=0.0,
        )
        item = _item("i1", domain="billing", confidence=0.0)
        with pytest.raises(KeyError):
            score_item(item, _signals(), bad_policy)


# ---------------------------------------------------------------------------
# build_reasons / build_why_included
# ---------------------------------------------------------------------------

class TestBuildReasons:
    def test_empty_breakdown(self):
        bd = ScoreBreakdown()
        assert build_reasons(bd) == []

    def test_single_dimension(self):
        bd = ScoreBreakdown(domain_score=6.0)
        reasons = build_reasons(bd)
        assert len(reasons) == 1
        assert "domain" in reasons[0]
        assert "+6" in reasons[0]

    def test_multiple_dimensions(self):
        bd = ScoreBreakdown(domain_score=6.0, intent_score=4.0)
        reasons = build_reasons(bd)
        assert len(reasons) == 2

    def test_negative_dimension_included(self):
        bd = ScoreBreakdown(superseded_penalty=-5.0)
        reasons = build_reasons(bd)
        assert len(reasons) == 1
        assert "superseded" in reasons[0].lower()


class TestBuildWhyIncluded:
    def test_empty_breakdown(self):
        bd = ScoreBreakdown()
        assert build_why_included(bd) == "no specific reason"

    def test_dominant_reason(self):
        bd = ScoreBreakdown(domain_score=6.0, intent_score=4.0)
        why = build_why_included(bd)
        assert "domain" in why

    def test_tie_includes_both(self):
        bd = ScoreBreakdown(domain_score=6.0, intent_score=6.0)
        why = build_why_included(bd)
        assert "domain" in why
        assert "intent" in why
