"""
Packer for the md-tod agent_memory pipeline.

Enforces per-type quotas, a global token budget, and preference group
deduplication, then assembles the final context pack dict.

Public API
----------
estimate_tokens(item) -> int
    Estimate the token count for a MemoryItem's summary.

select_with_quotas(scored, policy, mode) -> list[ScoredItem]
    Greedy selection enforcing quotas, token budget, and preference dedup.

pack_context(selected, signals, mode) -> dict
    Assemble the context pack dict from selected items and routing signals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent_memory.models import (
    MemoryType,
    Mode,
    RoutingSignals,
    ScoredItem,
    ScoringPolicy,
)
from agent_memory.scorer import build_why_included

# ---------------------------------------------------------------------------
# tiktoken import — catch ImportError at module level, fall back per spec
# ---------------------------------------------------------------------------

try:
    import tiktoken as _tiktoken
    _ENCODING = _tiktoken.get_encoding("cl100k_base")
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False
    _ENCODING = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Section name mapping: MemoryType → context pack key
# ---------------------------------------------------------------------------

_SECTION_NAMES: dict[MemoryType, str] = {
    MemoryType.PREFERENCE: "preferences",
    MemoryType.SESSION: "session_state",
    MemoryType.TURN: "recent_turns",
    MemoryType.FACT: "facts",
    MemoryType.PROCEDURE: "procedures",
    MemoryType.REASONING_STATE: "working_memory",
    MemoryType.REASONING_STEP: "reasoning_steps",
}


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(item: "ScoredItem | object") -> int:
    """
    Estimate the token count for a MemoryItem.

    Uses tiktoken ``cl100k_base`` encoding of ``item.summary`` plus 10
    overhead tokens when tiktoken is available.  Falls back to
    ``len(item.summary) // 4 + 20`` when tiktoken was unavailable at import
    time.

    The ImportError is caught once at module level — this function never
    raises ImportError itself.

    Parameters
    ----------
    item:
        A ``MemoryItem`` (or any object with a ``summary`` attribute).

    Returns
    -------
    int
        Estimated token count (always >= 10 with tiktoken, >= 20 fallback).
    """
    # Accept either a MemoryItem or a ScoredItem (extract .item if needed)
    from agent_memory.models import MemoryItem
    if isinstance(item, MemoryItem):
        summary = item.summary
    else:
        # ScoredItem or duck-typed object with .item
        try:
            summary = item.item.summary  # type: ignore[union-attr]
        except AttributeError:
            summary = item.summary  # type: ignore[union-attr]

    if _TIKTOKEN_AVAILABLE and _ENCODING is not None:
        return len(_ENCODING.encode(summary)) + 10
    else:
        return len(summary) // 4 + 20


# ---------------------------------------------------------------------------
# Preference group lookup helper
# ---------------------------------------------------------------------------

def _get_preference_group(
    item: "object",
    preference_groups: dict[str, str],
) -> str | None:
    """
    Find the preference group for a PREFERENCE memory item.

    Looks up the group by checking:
    1. The item's tags — if any tag matches a key in ``preference_groups``,
       return the corresponding group name.
    2. The last segment of ``memory_id`` after ``LTM#PREF#`` — if it matches
       a key in ``preference_groups``, return the corresponding group name.

    Returns ``None`` if no group is found (item is ungrouped).
    """
    from agent_memory.models import MemoryItem
    if isinstance(item, MemoryItem):
        memory_item = item
    else:
        try:
            memory_item = item.item  # type: ignore[union-attr]
        except AttributeError:
            return None

    # Check tags first
    for tag in memory_item.tags:
        if tag in preference_groups:
            return preference_groups[tag]

    # Check last segment of memory_id (after LTM#PREF#)
    mid = memory_item.memory_id
    if mid.startswith("LTM#PREF#"):
        key = mid[len("LTM#PREF#"):]
        if key in preference_groups:
            return preference_groups[key]

    return None


# ---------------------------------------------------------------------------
# select_with_quotas — Algorithm 4
# ---------------------------------------------------------------------------

def select_with_quotas(
    scored: list[ScoredItem],
    policy: ScoringPolicy,
    mode: Mode,
) -> list[ScoredItem]:
    """
    Greedy selection enforcing per-type quotas, token budget, and preference
    group deduplication (Algorithm 4 from the design document).

    Sort order (deterministic tiebreaker):
        pinned DESC, priority DESC, score DESC, confidence DESC, memory_id ASC

    Rules applied in order for each candidate:

    1. Skip ``REASONING_STATE`` and ``REASONING_STEP`` items when
       ``mode != EXECUTION``.
    2. Skip items whose type quota is exhausted (``policy.quotas``); types
       absent from ``policy.quotas`` are treated as unlimited.
    3. Skip preference items whose group is already represented in the
       selection (when ``policy.preference_groups`` is non-empty).
    4. Skip items whose token count would push the running total over
       ``policy.token_budget``; continue checking remaining candidates
       (a smaller item may still fit).

    Parameters
    ----------
    scored:
        All scored items that passed hard gates.
    policy:
        Scoring policy with quotas, token budget, and preference groups.
    mode:
        Current operating mode.

    Returns
    -------
    list[ScoredItem]
        Selected items in the order they were accepted (not re-sorted).
    """
    # Step 1: Sort deterministically
    sorted_items = sorted(
        scored,
        key=lambda si: (
            not si.item.pinned,          # pinned=True sorts first (False > True numerically)
            -si.item.priority,           # higher priority first
            -si.score,                   # higher score first
            -si.item.confidence,         # higher confidence first
            si.item.memory_id,           # lexicographic ascending as tiebreaker
        ),
    )

    # Step 2: Initialize counters
    quota_used: dict[MemoryType, int] = {t: 0 for t in MemoryType}
    pref_groups_used: set[str] = set()
    token_used: int = 0
    selected: list[ScoredItem] = []

    # Step 3: Greedy selection
    for si in sorted_items:
        mtype = si.item.memory_type

        # Rule 1: Skip reasoning items outside EXECUTION mode
        if mtype in (MemoryType.REASONING_STATE, MemoryType.REASONING_STEP):
            if mode != Mode.EXECUTION:
                continue

        # Rule 2: Check per-type quota (missing type = unlimited)
        if mtype in policy.quotas:
            if quota_used[mtype] >= policy.quotas[mtype]:
                continue

        # Rule 3: Preference group dedup (only when preference_groups is non-empty)
        group: str | None = None
        if mtype == MemoryType.PREFERENCE and policy.preference_groups:
            group = _get_preference_group(si.item, policy.preference_groups)
            if group is not None and group in pref_groups_used:
                continue

        # Rule 4: Token budget check — skip but continue (smaller items may fit)
        tokens = estimate_tokens(si.item)
        if token_used + tokens > policy.token_budget:
            continue

        # Accept item
        selected.append(si)
        quota_used[mtype] += 1
        token_used += tokens
        if mtype == MemoryType.PREFERENCE and group is not None:
            pref_groups_used.add(group)

    return selected


# ---------------------------------------------------------------------------
# pack_context — assemble context pack dict
# ---------------------------------------------------------------------------

def pack_context(
    selected: list[ScoredItem],
    signals: RoutingSignals,
    mode: Mode,
) -> dict:
    """
    Assemble the context pack dict from selected items and routing signals.

    Structure
    ---------
    - ``"mode"``: always present; equals ``mode.value``
    - ``"tod"``: always present; contains non-None/non-empty fields from
      ``signals`` (``domain``, ``intent``, ``slots``)
    - Section keys (``"preferences"``, ``"session_state"``, ``"recent_turns"``,
      ``"facts"``, ``"procedures"``, ``"working_memory"``, ``"reasoning_steps"``):
      present only when the item list for that section is non-empty

    Each item entry contains:
    - ``"id"``: ``item.memory_id``
    - ``"summary"``: ``item.summary``
    - ``"score"``: the numeric score
    - ``"why_included"``: human-readable dominant reason (from ``build_why_included``)
    - ``"provenance"``: ``item.memory_type.value``

    Parameters
    ----------
    selected:
        Items selected by ``select_with_quotas``.
    signals:
        Routing signals providing TOD context (domain, intent, slots).
    mode:
        Current operating mode.

    Returns
    -------
    dict
        The assembled context pack.
    """
    pack: dict = {}

    # Always include mode
    pack["mode"] = mode.value

    # Always include tod section (omit None/empty fields)
    tod: dict = {}
    domain = signals.top_domain
    if domain is not None and domain != "":
        tod["domain"] = domain
    intent = signals.top_intent
    if intent is not None and intent != "":
        tod["intent"] = intent
    slots = signals.resolved_slots
    if slots:  # omit if empty dict
        tod["slots"] = slots
    pack["tod"] = tod

    # Group items by memory type into sections
    sections: dict[str, list[dict]] = {}
    for si in selected:
        section_key = _SECTION_NAMES.get(si.item.memory_type)
        if section_key is None:
            # Unknown type — skip (should not happen with well-formed data)
            continue

        entry = {
            "id": si.item.memory_id,
            "summary": si.item.summary,
            "score": si.score,
            "why_included": build_why_included(si.breakdown),
            "provenance": si.item.memory_type.value,
        }

        if section_key not in sections:
            sections[section_key] = []
        sections[section_key].append(entry)

    # Add non-empty sections to pack
    for section_key, entries in sections.items():
        if entries:
            pack[section_key] = entries

    return pack
