"""
MemoryStore protocol and LocalMemoryStore implementation.

Converts raw dicts from LocalTable into typed MemoryItem objects and
provides the seven query methods used by the candidate generators.
"""

from __future__ import annotations

import json
from typing import Protocol

from agent_memory.backends.sqlite import LocalTable
from agent_memory.models import MemoryItem, MemoryType, SlotCondition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_slot_conditions(raw: object) -> dict[str, SlotCondition]:
    """
    Parse the ``slot_conditions`` field from a raw dict value.

    The stored format is a JSON-like dict:
        {"account_type": {"operator": "in", "values": ["premium"]}}

    Returns an empty dict if ``raw`` is None, empty, or not a dict.
    """
    if not raw or not isinstance(raw, dict):
        return {}
    result: dict[str, SlotCondition] = {}
    for slot_name, cond in raw.items():
        if isinstance(cond, dict):
            operator = cond.get("operator", "in")
            values = cond.get("values", [])
            result[slot_name] = SlotCondition(operator=operator, values=list(values))
    return result


def _parse_memory_type(subtype: object) -> MemoryType:
    """
    Map a subtype string (e.g. ``"fact"``) to a ``MemoryType`` enum value.

    Falls back to ``MemoryType.FACT`` for unknown/missing values.
    """
    if isinstance(subtype, str):
        try:
            return MemoryType(subtype)
        except ValueError:
            pass
    return MemoryType.FACT


def _dict_to_memory_item(raw: dict) -> MemoryItem:
    """
    Convert a raw dict (as returned by LocalTable) into a ``MemoryItem``.

    The ``sk`` field is used as ``memory_id``.  All optional fields fall back
    to sensible defaults when absent from the raw dict.
    """
    # slot_conditions may be stored as a nested dict or as a JSON string
    raw_slot_conditions = raw.get("slot_conditions")
    if isinstance(raw_slot_conditions, str):
        try:
            raw_slot_conditions = json.loads(raw_slot_conditions)
        except (json.JSONDecodeError, TypeError):
            raw_slot_conditions = {}

    return MemoryItem(
        memory_id=raw.get("sk", raw.get("memory_id", "")),
        memory_type=_parse_memory_type(raw.get("memory_type") or raw.get("subtype")),
        summary=raw.get("summary", ""),
        payload=raw.get("payload", {}),
        domain=raw.get("domain"),
        intents=list(raw.get("intents") or []),
        tags=list(raw.get("tags") or []),
        slot_conditions=_parse_slot_conditions(raw_slot_conditions),
        provides=list(raw.get("provides") or []),
        requires=list(raw.get("requires") or []),
        confidence=float(raw.get("confidence", 1.0)),
        pinned=bool(raw.get("pinned", False)),
        priority=int(raw.get("priority", 0)),
        version=int(raw.get("version", 0)),
        superseded_by=raw.get("superseded_by"),
        last_accessed_at=raw.get("last_accessed_at"),
        access_count=int(raw.get("access_count", 0)),
        expires_at=raw.get("expires_at"),
        ttl_seconds=raw.get("ttl_seconds"),
    )


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

class MemoryStore(Protocol):
    """Abstract interface over the storage backend."""

    def get_session_summary(self, user_id: str, session_id: str) -> MemoryItem | None:
        """Return the session summary item, or None if absent."""
        ...

    def get_recent_turns(
        self, user_id: str, session_id: str, n: int = 3
    ) -> list[MemoryItem]:
        """Return at most *n* most-recent turn items (SK descending)."""
        ...

    def get_reasoning_state(
        self, user_id: str, request_id: str
    ) -> MemoryItem | None:
        """Return the reasoning state item for *request_id*, or None."""
        ...

    def get_reasoning_steps(
        self, user_id: str, request_id: str
    ) -> list[MemoryItem]:
        """Return all reasoning step items for *request_id*."""
        ...

    def get_facts(
        self, user_id: str, domain: str | None = None
    ) -> list[MemoryItem]:
        """Return facts, optionally filtered to *domain*."""
        ...

    def get_procedures(
        self, user_id: str, domain: str | None = None
    ) -> list[MemoryItem]:
        """Return procedures, optionally filtered to *domain*."""
        ...

    def get_preferences(self, user_id: str) -> list[MemoryItem]:
        """Return all preference items for *user_id*."""
        ...


# ---------------------------------------------------------------------------
# Concrete implementation
# ---------------------------------------------------------------------------

class LocalMemoryStore:
    """
    Concrete ``MemoryStore`` backed by a ``LocalTable`` SQLite instance.

    All seven query methods convert raw dicts to ``MemoryItem`` objects and
    never raise when no items are found.
    """

    def __init__(self, table: LocalTable) -> None:
        self._table = table

    # ------------------------------------------------------------------
    # Session memory
    # ------------------------------------------------------------------

    def get_session_summary(self, user_id: str, session_id: str) -> MemoryItem | None:
        """
        Query ``SESS#{session_id}#SUMMARY`` for *user_id*.

        Returns a single ``MemoryItem`` or ``None``.
        """
        sk = f"SESS#{session_id}#SUMMARY"
        raw = self._table.get_item(user_id, sk)
        if raw is None:
            return None
        return _dict_to_memory_item(raw)

    def get_recent_turns(
        self, user_id: str, session_id: str, n: int = 3
    ) -> list[MemoryItem]:
        """
        Query ``SESS#{session_id}#TURN#`` prefix for *user_id*.

        Returns at most *n* items sorted by SK descending (most recent first).
        Returns ``[]`` when ``n <= 0``.
        """
        if n <= 0:
            return []
        sk_prefix = f"SESS#{session_id}#TURN#"
        rows = self._table.query(user_id, sk_prefix)
        # query returns SK ascending; reverse for most-recent-first
        rows_desc = list(reversed(rows))
        return [_dict_to_memory_item(r) for r in rows_desc[:n]]

    # ------------------------------------------------------------------
    # Reasoning memory
    # ------------------------------------------------------------------

    def get_reasoning_state(
        self, user_id: str, request_id: str
    ) -> MemoryItem | None:
        """
        Query ``REQ#{request_id}#META`` for *user_id*.

        Returns a single ``MemoryItem`` or ``None``.
        """
        sk = f"REQ#{request_id}#META"
        raw = self._table.get_item(user_id, sk)
        if raw is None:
            return None
        return _dict_to_memory_item(raw)

    def get_reasoning_steps(
        self, user_id: str, request_id: str
    ) -> list[MemoryItem]:
        """
        Query ``REQ#{request_id}#STEP#`` prefix for *user_id*.

        Returns all matching items.
        """
        sk_prefix = f"REQ#{request_id}#STEP#"
        rows = self._table.query(user_id, sk_prefix)
        return [_dict_to_memory_item(r) for r in rows]

    # ------------------------------------------------------------------
    # Long-term memory
    # ------------------------------------------------------------------

    def get_facts(
        self, user_id: str, domain: str | None = None
    ) -> list[MemoryItem]:
        """
        Query facts for *user_id*.

        - ``domain`` is non-None → prefix ``LTM#FACT#{domain}#``
        - ``domain`` is None    → prefix ``LTM#FACT#``
        """
        if domain is not None:
            sk_prefix = f"LTM#FACT#{domain}#"
        else:
            sk_prefix = "LTM#FACT#"
        rows = self._table.query(user_id, sk_prefix)
        return [_dict_to_memory_item(r) for r in rows]

    def get_procedures(
        self, user_id: str, domain: str | None = None
    ) -> list[MemoryItem]:
        """
        Query procedures for *user_id*.

        - ``domain`` is non-None → prefix ``LTM#PROC#{domain}#``
        - ``domain`` is None    → prefix ``LTM#PROC#``
        """
        if domain is not None:
            sk_prefix = f"LTM#PROC#{domain}#"
        else:
            sk_prefix = "LTM#PROC#"
        rows = self._table.query(user_id, sk_prefix)
        return [_dict_to_memory_item(r) for r in rows]

    def get_preferences(self, user_id: str) -> list[MemoryItem]:
        """
        Query ``LTM#PREF#`` prefix for *user_id*.

        Returns all matching preference items.
        """
        sk_prefix = "LTM#PREF#"
        rows = self._table.query(user_id, sk_prefix)
        return [_dict_to_memory_item(r) for r in rows]
