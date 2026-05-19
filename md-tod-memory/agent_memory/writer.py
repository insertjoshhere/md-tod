"""
MemoryWriter — rule-based persistence of all memory types after each turn.

After each dialogue turn, ``after_turn`` writes user/assistant turns, session
summaries, facts, preferences, and reasoning state/steps to the SQLite store
with explicit TTLs and returns a full ``WriteResult`` audit trail.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Any

from agent_memory.backends.sqlite import LocalTable
from agent_memory.models import MemoryType, WriteOp, WriteResult


class MemoryWriter:
    """
    Persists all memory types after each dialogue turn.

    Args:
        table: The ``LocalTable`` instance to write to.
        ttl_long_term: TTL in seconds for long-term items (facts, preferences,
            procedures). Default: 15,552,000 (6 months).
        ttl_session: TTL in seconds for session summaries. Default: 259,200
            (3 days).
        ttl_turn: TTL in seconds for turn items. Default: 86,400 (24 hours).
        ttl_reasoning: TTL in seconds for reasoning state/step items.
            Default: 3,600 (1 hour).
    """

    def __init__(
        self,
        table: LocalTable,
        ttl_long_term: int = 15_552_000,
        ttl_session: int = 259_200,
        ttl_turn: int = 86_400,
        ttl_reasoning: int = 3_600,
    ) -> None:
        self._table = table
        self._ttl_long_term = ttl_long_term
        self._ttl_session = ttl_session
        self._ttl_turn = ttl_turn
        self._ttl_reasoning = ttl_reasoning

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def after_turn(
        self,
        user_id: str,
        session_id: str,
        assistant_response: str,
        signals: Any = None,
        new_facts: list[dict] | None = None,
        new_preferences: list[dict] | None = None,
        reasoning_state: dict | None = None,
        reasoning_step: dict | None = None,
        session_summary: dict | None = None,
        store_turns: bool = True,
    ) -> WriteResult:
        """
        Persist all memory types for the current turn.

        Validation is performed upfront (fail-fast) before any writes are made.
        If validation fails, a ``ValueError`` is raised and no ``put_item``
        calls are made.

        Args:
            user_id: The user's identifier (PK in the store). Must be non-empty.
            session_id: The session identifier. Must be non-empty.
            assistant_response: The assistant's response text. Must be non-empty.
            signals: Optional ``RoutingSignals`` for the turn (used to extract
                the user message when writing turns).
            new_facts: Optional list of fact dicts. Each must have ``domain``,
                ``fact_id``, and ``summary`` fields.
            new_preferences: Optional list of preference dicts. Each must have
                a ``key`` field.
            reasoning_state: Optional dict with ``request_id`` field.
            reasoning_step: Optional dict with ``request_id`` and ``index``
                fields.
            session_summary: Optional dict to write as the session summary.
            store_turns: If ``True`` (default), write both the user and
                assistant turn items.

        Returns:
            ``WriteResult`` with one ``WriteOp`` per ``put_item`` call made.

        Raises:
            ValueError: If any required field is missing/empty, or if
                ``new_facts`` entries are missing required fields, or if
                ``reasoning_step`` is missing ``request_id`` or ``index``.
        """
        # ------------------------------------------------------------------
        # Step 1: Validate all inputs upfront (fail-fast — no writes yet)
        # ------------------------------------------------------------------
        if not user_id:
            raise ValueError("user_id must be a non-empty string")
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        if not assistant_response:
            raise ValueError("assistant_response must be a non-empty string")

        if new_facts:
            for i, fact in enumerate(new_facts):
                for required_field in ("domain", "fact_id", "summary"):
                    if not fact.get(required_field):
                        raise ValueError(
                            f"new_facts[{i}] is missing required field {required_field!r}"
                        )

        if reasoning_step is not None:
            if not reasoning_step.get("request_id"):
                raise ValueError(
                    "reasoning_step is missing required field 'request_id'"
                )
            if reasoning_step.get("index") is None:
                raise ValueError(
                    "reasoning_step is missing required field 'index'"
                )

        # ------------------------------------------------------------------
        # Step 2: Compute a shared timestamp for this turn
        # ------------------------------------------------------------------
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%dT%H%M%S%f")

        ops: list[WriteOp] = []

        # ------------------------------------------------------------------
        # Step 3: Write turns
        # ------------------------------------------------------------------
        if store_turns:
            user_message = ""
            if signals is not None and hasattr(signals, "message"):
                user_message = signals.message or ""

            user_sk = f"SESS#{session_id}#TURN#{timestamp}U"
            asst_sk = f"SESS#{session_id}#TURN#{timestamp}A"

            user_expires = self._compute_expires(None, False, self._ttl_turn, now)
            asst_expires = self._compute_expires(None, False, self._ttl_turn, now)

            self._table.put_item(
                user_id,
                user_sk,
                memory_type=MemoryType.TURN.value,
                summary=user_message,
                expires_at=user_expires,
            )
            ops.append(WriteOp(pk=user_id, sk=user_sk, memory_type=MemoryType.TURN, action="put"))

            self._table.put_item(
                user_id,
                asst_sk,
                memory_type=MemoryType.TURN.value,
                summary=assistant_response,
                expires_at=asst_expires,
            )
            ops.append(WriteOp(pk=user_id, sk=asst_sk, memory_type=MemoryType.TURN, action="put"))

        # ------------------------------------------------------------------
        # Step 4: Write session summary
        # ------------------------------------------------------------------
        if session_summary is not None:
            sk = f"SESS#{session_id}#SUMMARY"
            ttl_seconds = session_summary.get("ttl_seconds")
            pinned = bool(session_summary.get("pinned", False))
            expires = self._compute_expires(ttl_seconds, pinned, self._ttl_session, now)

            self._table.put_item(
                user_id,
                sk,
                memory_type=MemoryType.SESSION.value,
                expires_at=expires,
                **self._strip_meta(session_summary),
            )
            ops.append(WriteOp(pk=user_id, sk=sk, memory_type=MemoryType.SESSION, action="put"))

        # ------------------------------------------------------------------
        # Step 5: Write facts
        # ------------------------------------------------------------------
        if new_facts:
            for fact in new_facts:
                domain = fact["domain"]
                fact_id = fact["fact_id"]
                sk = f"LTM#FACT#{domain}#{fact_id}"
                ttl_seconds = fact.get("ttl_seconds")
                pinned = bool(fact.get("pinned", False))
                expires = self._compute_expires(ttl_seconds, pinned, self._ttl_long_term, now)

                self._table.put_item(
                    user_id,
                    sk,
                    memory_type="fact",
                    expires_at=expires,
                    **self._strip_meta(fact),
                )
                ops.append(WriteOp(pk=user_id, sk=sk, memory_type=MemoryType.FACT, action="put"))

        # ------------------------------------------------------------------
        # Step 6: Write preferences
        # ------------------------------------------------------------------
        if new_preferences:
            for pref in new_preferences:
                key = pref["key"]
                sk = f"LTM#PREF#{key}"
                ttl_seconds = pref.get("ttl_seconds")
                pinned = bool(pref.get("pinned", False))
                expires = self._compute_expires(ttl_seconds, pinned, self._ttl_long_term, now)

                self._table.put_item(
                    user_id,
                    sk,
                    memory_type=MemoryType.PREFERENCE.value,
                    expires_at=expires,
                    **self._strip_meta(pref),
                )
                ops.append(WriteOp(pk=user_id, sk=sk, memory_type=MemoryType.PREFERENCE, action="put"))

        # ------------------------------------------------------------------
        # Step 7: Write reasoning state
        # ------------------------------------------------------------------
        if reasoning_state is not None:
            request_id = reasoning_state["request_id"]
            sk = f"REQ#{request_id}#META"
            ttl_seconds = reasoning_state.get("ttl_seconds")
            pinned = bool(reasoning_state.get("pinned", False))
            expires = self._compute_expires(ttl_seconds, pinned, self._ttl_reasoning, now)

            self._table.put_item(
                user_id,
                sk,
                memory_type=MemoryType.REASONING_STATE.value,
                expires_at=expires,
                **self._strip_meta(reasoning_state),
            )
            ops.append(WriteOp(pk=user_id, sk=sk, memory_type=MemoryType.REASONING_STATE, action="put"))

        # ------------------------------------------------------------------
        # Step 8: Write reasoning step
        # ------------------------------------------------------------------
        if reasoning_step is not None:
            request_id = reasoning_step["request_id"]
            index = reasoning_step["index"]
            sk = f"REQ#{request_id}#STEP#{index:04d}"
            ttl_seconds = reasoning_step.get("ttl_seconds")
            pinned = bool(reasoning_step.get("pinned", False))
            expires = self._compute_expires(ttl_seconds, pinned, self._ttl_reasoning, now)

            self._table.put_item(
                user_id,
                sk,
                memory_type=MemoryType.REASONING_STEP.value,
                expires_at=expires,
                **self._strip_meta(reasoning_step),
            )
            ops.append(WriteOp(pk=user_id, sk=sk, memory_type=MemoryType.REASONING_STEP, action="put"))

        return WriteResult(ops=ops)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_expires(
        self,
        ttl_seconds: int | None,
        pinned: bool,
        default_ttl: int,
        now: datetime,
    ) -> str | None:
        """
        Compute the ``expires_at`` ISO 8601 UTC string for a written item.

        TTL hierarchy (highest priority first):
        1. Explicit ``ttl_seconds`` (must be a positive integer) → ``now + ttl_seconds``
        2. ``pinned=True`` → ``None`` (no expiry)
        3. Category default TTL → ``now + default_ttl``

        Args:
            ttl_seconds: Explicit TTL override from the item dict, or ``None``.
            pinned: Whether the item is pinned (no expiry).
            default_ttl: The category default TTL in seconds.
            now: The current UTC datetime.

        Returns:
            ISO 8601 UTC string like ``"2024-01-01T12:00:00Z"``, or ``None``
            if the item is pinned.
        """
        if isinstance(ttl_seconds, int) and ttl_seconds > 0:
            expires_dt = now + timedelta(seconds=ttl_seconds)
            return self._format_expires(expires_dt)
        if pinned:
            return None
        expires_dt = now + timedelta(seconds=default_ttl)
        return self._format_expires(expires_dt)

    @staticmethod
    def _format_expires(dt: datetime) -> str:
        """Format a datetime as an ISO 8601 UTC string ending in 'Z'."""
        # Produce "2024-01-01T12:00:00Z" format
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    @staticmethod
    def _strip_meta(d: dict) -> dict:
        """
        Return a copy of ``d`` with internal meta-keys removed.

        Strips ``ttl_seconds``, ``pinned``, ``pk``, and ``sk`` so they are
        not double-stored in the ``data`` column alongside the computed
        ``expires_at``.
        """
        skip = {"ttl_seconds", "pinned", "pk", "sk"}
        return {k: v for k, v in d.items() if k not in skip}
