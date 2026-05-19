"""
Router for the md-tod agent_memory pipeline.

Top-level orchestrator that wires all pipeline components together via
``route_and_select``.

Public API
----------
decide_mode(signals, store) -> Mode
    Determine the operating mode (EXECUTION, CONSULT, or WRAP_UP).

route_and_select(signals, store, policy=None, generators=None) -> ContextSelection
    Run the full read pipeline and return a ContextSelection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent_memory.candidates import DEFAULT_GENERATORS, CandidateGenerator
from agent_memory.models import (
    ContextSelection,
    DEFAULT_POLICY,
    MemoryItem,
    Mode,
    RetrievalLog,
    RoutingSignals,
    ScoredItem,
    ScoringPolicy,
)
from agent_memory.packer import estimate_tokens, pack_context, select_with_quotas
from agent_memory.scorer import apply_hard_gates, score_item

if TYPE_CHECKING:
    from agent_memory.store import MemoryStore


# ---------------------------------------------------------------------------
# Wrap-up keyword set
# ---------------------------------------------------------------------------

_WRAP_UP_KEYWORDS: tuple[str, ...] = (
    "bye",
    "goodbye",
    "thanks",
    "that's all",
    "done",
    "exit",
    "quit",
)


# ---------------------------------------------------------------------------
# decide_mode — Algorithm 1
# ---------------------------------------------------------------------------

def decide_mode(signals: RoutingSignals, store: "MemoryStore") -> Mode:
    """
    Determine the operating mode for the current turn (Algorithm 1).

    Decision order:

    1. **EXECUTION** — if ``signals.active_request_id`` is set *and*
       ``store.get_reasoning_state(user_id, active_request_id)`` returns a
       non-``None`` item.
    2. **WRAP_UP** — if any wrap-up keyword (``"bye"``, ``"goodbye"``,
       ``"thanks"``, ``"that's all"``, ``"done"``, ``"exit"``, ``"quit"``)
       appears in ``signals.message.lower()``.
    3. **CONSULT** — default when neither condition above is met.

    Parameters
    ----------
    signals:
        Current routing signals from the dialogue framework.
    store:
        Memory store used to check for an active reasoning state.

    Returns
    -------
    Mode
        Exactly one of ``Mode.EXECUTION``, ``Mode.CONSULT``, or
        ``Mode.WRAP_UP``.
    """
    # --- Check EXECUTION condition ---
    if signals.active_request_id is not None:
        state = store.get_reasoning_state(signals.user_id, signals.active_request_id)
        if state is not None:
            return Mode.EXECUTION

    # --- Check WRAP_UP condition ---
    message_lower = signals.message.lower()
    for keyword in _WRAP_UP_KEYWORDS:
        if keyword in message_lower:
            return Mode.WRAP_UP

    # --- Default: CONSULT ---
    return Mode.CONSULT


# ---------------------------------------------------------------------------
# route_and_select — full read pipeline
# ---------------------------------------------------------------------------

def route_and_select(
    signals: RoutingSignals,
    store: "MemoryStore",
    policy: ScoringPolicy | None = None,
    generators: list[CandidateGenerator] | None = None,
) -> ContextSelection:
    """
    Run the full memory retrieval pipeline and return a ``ContextSelection``.

    Pipeline steps:

    1. Resolve defaults: use ``DEFAULT_POLICY`` when *policy* is ``None``;
       use ``DEFAULT_GENERATORS`` when *generators* is ``None``.
    2. Call ``decide_mode`` to determine the operating mode.
    3. Run all generators; collect all returned ``MemoryItem`` objects.
    4. Deduplicate by ``memory_id`` (keep first occurrence).
    5. Record ``candidates_count`` (deduplicated count before gating).
    6. Call ``apply_hard_gates``; collect passed items and rejected items.
    7. Score all passed items with ``score_item``; extract
       ``current_step_requires`` from the reasoning state payload when
       ``mode == EXECUTION``.
    8. Call ``select_with_quotas`` to enforce quotas and token budget.
    9. Call ``pack_context`` to assemble the context pack dict.
    10. Build and return a ``ContextSelection`` with a ``RetrievalLog``.

    Guarantees:
    - No ``memory_id`` in ``retrieval_log.rejected`` also appears in
      ``selected_items``.
    - ``retrieval_log.candidates_count >= len(selected_items)``.
    - Returns a valid ``ContextSelection`` with empty ``selected_items`` and
      a minimal ``context_pack`` (``"mode"`` + ``"tod"`` keys only) when the
      store is empty or no items pass gates.
    - Deterministic: identical inputs always produce identical outputs.

    Parameters
    ----------
    signals:
        Current routing signals from the dialogue framework.
    store:
        Memory store implementing the ``MemoryStore`` protocol.
    policy:
        Scoring policy; defaults to ``DEFAULT_POLICY`` when ``None``.
    generators:
        List of candidate generators; defaults to ``DEFAULT_GENERATORS``
        when ``None``.

    Returns
    -------
    ContextSelection
        Assembled context pack plus full audit trail.
    """
    # Step 1: Resolve defaults
    if policy is None:
        policy = DEFAULT_POLICY
    if generators is None:
        generators = DEFAULT_GENERATORS

    # Step 2: Determine mode
    mode = decide_mode(signals, store)

    # Step 3: Run all generators and collect MemoryItem objects
    raw_candidates: list[MemoryItem] = []
    for generator in generators:
        items = generator.generate(store, signals, mode)
        raw_candidates.extend(items)

    # Step 4: Deduplicate by memory_id (keep first occurrence)
    seen_ids: set[str] = set()
    deduped_candidates: list[MemoryItem] = []
    for item in raw_candidates:
        if item.memory_id not in seen_ids:
            seen_ids.add(item.memory_id)
            deduped_candidates.append(item)

    # Step 5: Record candidates_count (before gating)
    candidates_count = len(deduped_candidates)

    # Step 6: Apply hard gates
    passed, rejected = apply_hard_gates(deduped_candidates, signals, policy)

    # Step 7: Extract current_step_requires from reasoning state when in EXECUTION mode
    current_step_requires: list[str] | None = None
    if mode == Mode.EXECUTION:
        # Find the REASONING_STATE item among passed items (if any)
        from agent_memory.models import MemoryType
        for item in passed:
            if item.memory_type == MemoryType.REASONING_STATE:
                current_step_requires = item.payload.get("requires", [])
                break

    # Score all passed items
    scored: list[ScoredItem] = [
        score_item(item, signals, policy, current_step_requires)
        for item in passed
    ]

    # Step 8: Select with quotas and token budget
    selected: list[ScoredItem] = select_with_quotas(scored, policy, mode)

    # Step 9: Assemble context pack
    context_pack = pack_context(selected, signals, mode)

    # Step 10: Compute token budget usage
    token_budget_used = sum(estimate_tokens(si.item) for si in selected)

    # Build signals_summary dict
    signals_summary: dict = {
        "user_id": signals.user_id,
        "session_id": signals.session_id,
        "top_domain": signals.top_domain,
        "top_intent": signals.top_intent,
        "resolved_slots": signals.resolved_slots,
    }

    # Build RetrievalLog
    # NOTE: `scored` in the log contains ALL scored items (before quota selection),
    # not just the selected ones — per the design spec.
    retrieval_log = RetrievalLog(
        mode=mode,
        signals_summary=signals_summary,
        candidates_count=candidates_count,
        rejected=rejected,
        scored=scored,
        selected=selected,
        token_budget_used=token_budget_used,
        token_budget_total=policy.token_budget,
    )

    return ContextSelection(
        selected_items=selected,
        context_pack=context_pack,
        retrieval_log=retrieval_log,
        mode=mode,
    )
