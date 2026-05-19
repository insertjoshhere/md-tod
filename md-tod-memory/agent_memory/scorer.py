"""
Scorer for the md-tod agent_memory pipeline.

Applies hard gates (binary reject filters) and computes deterministic
weighted scores for each candidate memory item.

Public API
----------
apply_hard_gates(items, signals, policy, now_utc=None)
    Partition items into (passed, rejected).

score_item(item, signals, policy, current_step_requires=None)
    Compute a weighted ScoreBreakdown and total score.

build_reasons(breakdown) -> list[str]
    Return one human-readable string per non-zero score dimension.

build_why_included(breakdown) -> str
    Return a single summary string of the dominant reason(s).
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from datetime import datetime
from typing import TYPE_CHECKING

from agent_memory.models import (
    MemoryItem,
    MemoryType,
    RejectedItem,
    RoutingSignals,
    ScoreBreakdown,
    ScoredItem,
    ScoringPolicy,
)


# ---------------------------------------------------------------------------
# ISO 8601 UTC parsing helper
# ---------------------------------------------------------------------------

def _parse_iso(iso_str: str) -> datetime:
    """
    Parse an ISO 8601 UTC timestamp string into a naive UTC datetime.

    Handles both ``2024-01-01T12:00:00Z`` and ``2024-01-01T12:00:00+00:00``
    formats by stripping timezone info after converting to UTC.
    """
    # Python 3.11+ supports fromisoformat with 'Z'; for 3.10 compatibility
    # we normalise the trailing 'Z' to '+00:00'.
    normalised = iso_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalised)
    # Convert to naive UTC (strip tzinfo) so comparisons with datetime.utcnow() work.
    if dt.tzinfo is not None:
        # Remove tzinfo — we assume all stored timestamps are UTC.
        dt = dt.replace(tzinfo=None)
    return dt


# ---------------------------------------------------------------------------
# Hard gates
# ---------------------------------------------------------------------------

def apply_hard_gates(
    items: list[MemoryItem],
    signals: RoutingSignals,
    policy: ScoringPolicy,
    now_utc: datetime | None = None,
) -> tuple[list[MemoryItem], list[RejectedItem]]:
    """
    Partition *items* into ``(passed, rejected)`` by applying up to three
    binary hard gates in order.

    Gates (applied in order; first failure wins):

    1. **SUPERSEDED** — enabled when ``policy.hard_gate_superseded`` is True.
       Rejects any item whose ``superseded_by`` is not ``None``.

    2. **SLOT_CONDITION** — enabled when ``policy.hard_gate_slot_condition``
       is True.  For each ``(slot_name, condition)`` in
       ``item.slot_conditions``, calls
       ``condition.satisfied_by(signals.resolved_slots.get(slot_name))``.
       Absent slots resolve to ``None``, which always passes.  Rejects on
       the first unsatisfied condition.

    3. **TTL_EXPIRED** — enabled when ``policy.hard_gate_ttl_expired`` is
       True.  Rejects any item whose ``expires_at`` is set and earlier than
       *now_utc*.

    Parameters
    ----------
    items:
        Deduplicated list of candidate ``MemoryItem`` objects.
    signals:
        Current routing signals (used for slot resolution).
    policy:
        Scoring policy controlling which gates are active.
    now_utc:
        Current UTC time (naive datetime).  Defaults to
        ``datetime.utcnow()`` when ``None``.

    Returns
    -------
    (passed, rejected):
        ``len(passed) + len(rejected) == len(items)``; every rejected item
        carries exactly one ``reason_code``.
    """
    if now_utc is None:
        now_utc = datetime.utcnow()

    passed: list[MemoryItem] = []
    rejected: list[RejectedItem] = []
    resolved = signals.resolved_slots  # compute once

    for item in items:
        # ----------------------------------------------------------------
        # Gate 1: SUPERSEDED
        # ----------------------------------------------------------------
        if policy.hard_gate_superseded and item.superseded_by is not None:
            rejected.append(
                RejectedItem(
                    memory_id=item.memory_id,
                    reason_code="SUPERSEDED",
                    details=item.superseded_by,
                )
            )
            continue

        # ----------------------------------------------------------------
        # Gate 2: SLOT_CONDITION
        # ----------------------------------------------------------------
        if policy.hard_gate_slot_condition and item.slot_conditions:
            slot_failed = False
            for slot_name, condition in item.slot_conditions.items():
                slot_val = resolved.get(slot_name)  # None when absent
                if not condition.satisfied_by(slot_val):
                    rejected.append(
                        RejectedItem(
                            memory_id=item.memory_id,
                            reason_code="SLOT_CONDITION",
                            details=slot_name,
                        )
                    )
                    slot_failed = True
                    break
            if slot_failed:
                continue

        # ----------------------------------------------------------------
        # Gate 3: TTL_EXPIRED
        # ----------------------------------------------------------------
        if policy.hard_gate_ttl_expired and item.expires_at is not None:
            if _parse_iso(item.expires_at) < now_utc:
                rejected.append(
                    RejectedItem(
                        memory_id=item.memory_id,
                        reason_code="TTL_EXPIRED",
                        details=item.expires_at,
                    )
                )
                continue

        passed.append(item)

    return passed, rejected


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

def score_item(
    item: MemoryItem,
    signals: RoutingSignals,
    policy: ScoringPolicy,
    current_step_requires: list[str] | None = None,
) -> ScoredItem:
    """
    Compute a deterministic weighted score for *item* given *signals* and
    *policy*.

    Scoring dimensions (Algorithm 3 from the design document):

    - **Domain** — exact match ``+domain_exact``; partial match
      ``+domain_partial`` (substring check: ``item.domain in
      signals.top_domain``).
    - **Intent** — ``+intent`` if ``signals.top_intent in item.intents``.
    - **Slot** — ``+slot_per_match`` per matching slot (``slot_val in
      item.tags`` OR ``slot_name in item.provides``), capped at
      ``int(policy.weights["slot_cap"])`` matches.
    - **Step match** — ``+step_match`` if any ``req in item.provides`` for
      ``req in current_step_requires``.
    - **Confidence** — ``+confidence_high`` if ``>= 0.8``;
      ``+confidence_mid`` if ``>= 0.5``.
    - **Recency** — ``+recency`` for ``TURN`` items only.
    - **Pinned** — ``+pinned`` if ``item.pinned``.
    - **Superseded penalty** — ``+superseded_penalty`` (negative weight) if
      ``item.superseded_by is not None``.

    Raises
    ------
    KeyError
        If any required weight key is absent from ``policy.weights``.

    Returns
    -------
    ScoredItem
        ``si.score == sum(si.breakdown.__dict__.values())``
    """
    w = policy.weights  # shorthand; KeyError propagates naturally

    breakdown = ScoreBreakdown()

    # ----------------------------------------------------------------
    # Domain score
    # ----------------------------------------------------------------
    if item.domain is not None:
        if item.domain == signals.top_domain:
            breakdown.domain_score += w["domain_exact"]
        elif signals.top_domain is not None and item.domain in signals.top_domain:
            breakdown.domain_score += w["domain_partial"]

    # ----------------------------------------------------------------
    # Intent score
    # ----------------------------------------------------------------
    if signals.top_intent is not None and signals.top_intent in item.intents:
        breakdown.intent_score += w["intent"]

    # ----------------------------------------------------------------
    # Slot score (capped)
    # ----------------------------------------------------------------
    slot_cap = int(w["slot_cap"])
    match_count = 0
    for slot_name, slot_val in signals.resolved_slots.items():
        if match_count >= slot_cap:
            break
        if slot_val in item.tags or slot_name in item.provides:
            breakdown.slot_score += w["slot_per_match"]
            match_count += 1

    # ----------------------------------------------------------------
    # Step match score
    # ----------------------------------------------------------------
    if current_step_requires:
        for req in current_step_requires:
            if req in item.provides:
                breakdown.step_match_score += w["step_match"]
                break  # only one step-match bonus per item

    # ----------------------------------------------------------------
    # Confidence score
    # ----------------------------------------------------------------
    if item.confidence >= 0.8:
        breakdown.confidence_score += w["confidence_high"]
    elif item.confidence >= 0.5:
        breakdown.confidence_score += w["confidence_mid"]

    # ----------------------------------------------------------------
    # Recency score (TURN items only)
    # ----------------------------------------------------------------
    if item.memory_type == MemoryType.TURN:
        breakdown.recency_score += w["recency"]

    # ----------------------------------------------------------------
    # Pinned bonus
    # ----------------------------------------------------------------
    if item.pinned:
        breakdown.pinned_score += w["pinned"]

    # ----------------------------------------------------------------
    # Superseded penalty (soft signal — item passed hard gate)
    # ----------------------------------------------------------------
    if item.superseded_by is not None:
        breakdown.superseded_penalty += w["superseded_penalty"]

    # ----------------------------------------------------------------
    # Total score = sum of all breakdown fields
    # ----------------------------------------------------------------
    total = (
        breakdown.domain_score
        + breakdown.intent_score
        + breakdown.slot_score
        + breakdown.step_match_score
        + breakdown.confidence_score
        + breakdown.recency_score
        + breakdown.pinned_score
        + breakdown.superseded_penalty
    )

    return ScoredItem(item=item, score=total, breakdown=breakdown)


# ---------------------------------------------------------------------------
# Reason builders
# ---------------------------------------------------------------------------

# Human-readable labels for each ScoreBreakdown field.
_DIMENSION_LABELS: dict[str, str] = {
    "domain_score": "domain match",
    "intent_score": "intent match",
    "slot_score": "slot match",
    "step_match_score": "step requirement match",
    "confidence_score": "high confidence",
    "recency_score": "recent turn",
    "pinned_score": "pinned",
    "superseded_penalty": "superseded (penalty)",
}


def build_reasons(breakdown: ScoreBreakdown) -> list[str]:
    """
    Return a list of human-readable strings, one per non-zero score dimension.

    The order follows the field declaration order of ``ScoreBreakdown``.

    Example
    -------
    >>> build_reasons(ScoreBreakdown(domain_score=6.0, intent_score=4.0))
    ['domain match (+6.0)', 'intent match (+4.0)']
    """
    reasons: list[str] = []
    for f in dataclass_fields(breakdown):
        value: float = getattr(breakdown, f.name)
        if value != 0.0:
            label = _DIMENSION_LABELS.get(f.name, f.name)
            sign = "+" if value >= 0 else ""
            reasons.append(f"{label} ({sign}{value:g})")
    return reasons


def build_why_included(breakdown: ScoreBreakdown) -> str:
    """
    Return a single human-readable string summarising the dominant reason(s)
    an item was included.

    The dominant reason is the dimension with the largest absolute value.
    When multiple dimensions tie, all are listed.  If no dimension is
    non-zero, returns ``"no specific reason"``.

    Example
    -------
    >>> build_why_included(ScoreBreakdown(domain_score=6.0, intent_score=4.0))
    'domain match'
    """
    reasons = build_reasons(breakdown)
    if not reasons:
        return "no specific reason"

    # Find the maximum absolute value across all non-zero dimensions.
    max_abs = 0.0
    for f in dataclass_fields(breakdown):
        value: float = getattr(breakdown, f.name)
        if abs(value) > max_abs:
            max_abs = abs(value)

    # Collect all dimensions that share the maximum absolute value.
    dominant: list[str] = []
    for f in dataclass_fields(breakdown):
        value = getattr(breakdown, f.name)
        if abs(value) == max_abs and value != 0.0:
            dominant.append(_DIMENSION_LABELS.get(f.name, f.name))

    return ", ".join(dominant)
