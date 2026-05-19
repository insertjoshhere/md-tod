"""
Candidate generators for the md-tod agent_memory pipeline.

Each generator performs broad recall from the store for a specific memory
category.  The router runs all generators, deduplicates the results by
``memory_id``, and passes the combined list to the hard-gate / scorer stage.

Generator query mapping:

| Generator                      | Store Method(s)                                  | Active Modes          |
|-------------------------------|--------------------------------------------------|-----------------------|
| SessionCandidateGenerator      | get_session_summary(user_id, session_id)         | All                   |
| RecentTurnsCandidateGenerator  | get_recent_turns(user_id, session_id)            | All                   |
| PreferenceCandidateGenerator   | get_preferences(user_id)                         | All                   |
| ActiveRequestCandidateGenerator| get_reasoning_state + get_reasoning_steps        | EXECUTION only        |
| DomainFactCandidateGenerator   | get_facts(user_id, top_domain)                   | CONSULT + EXECUTION   |
| ProcedureCandidateGenerator    | get_procedures(user_id, top_domain)              | CONSULT + EXECUTION   |
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from agent_memory.models import MemoryItem, Mode, RoutingSignals

if TYPE_CHECKING:
    from agent_memory.store import MemoryStore


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

class CandidateGenerator(Protocol):
    """
    Protocol for all candidate generators.

    Each implementation queries the store for a specific memory category and
    returns a (possibly empty) list of ``MemoryItem`` objects.
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        """Return candidate memory items for the given store, signals, and mode."""
        ...


# ---------------------------------------------------------------------------
# Concrete generators
# ---------------------------------------------------------------------------

class SessionCandidateGenerator:
    """
    Always-active generator that retrieves the current session summary.

    Calls ``get_session_summary(user_id, session_id)`` regardless of mode.
    Returns ``[item]`` when a summary exists, or ``[]`` when it does not.
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        item = store.get_session_summary(signals.user_id, signals.session_id)
        if item is None:
            return []
        return [item]


class RecentTurnsCandidateGenerator:
    """
    Always-active generator that retrieves recent conversation turns.

    Calls ``get_recent_turns(user_id, session_id)`` regardless of mode.
    Returns whatever the store provides (may be empty).
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        return store.get_recent_turns(signals.user_id, signals.session_id)


class PreferenceCandidateGenerator:
    """
    Always-active generator that retrieves user preferences.

    Calls ``get_preferences(user_id)`` regardless of mode.
    Returns whatever the store provides (may be empty).
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        return store.get_preferences(signals.user_id)


class ActiveRequestCandidateGenerator:
    """
    EXECUTION-mode-only generator for active reasoning state and steps.

    Returns ``[]`` immediately when:
    - ``mode`` is not ``EXECUTION``, or
    - ``signals.active_request_id`` is ``None``.

    Otherwise calls both ``get_reasoning_state`` and ``get_reasoning_steps``
    and returns the combined results (filtering out ``None`` from the state
    call).
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        if mode != Mode.EXECUTION:
            return []
        if signals.active_request_id is None:
            return []

        results: list[MemoryItem] = []

        state = store.get_reasoning_state(signals.user_id, signals.active_request_id)
        if state is not None:
            results.append(state)

        steps = store.get_reasoning_steps(signals.user_id, signals.active_request_id)
        results.extend(steps)

        return results


class DomainFactCandidateGenerator:
    """
    CONSULT + EXECUTION generator for domain-specific facts.

    Returns ``[]`` immediately when ``mode`` is ``WRAP_UP``.

    Otherwise calls ``get_facts(user_id, signals.top_domain)``, passing
    ``None`` as the domain when ``signals.top_domain`` is ``None`` (which
    retrieves all facts for the user).
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        if mode == Mode.WRAP_UP:
            return []
        # top_domain may be None — store.get_facts handles None by returning all facts
        return store.get_facts(signals.user_id, signals.top_domain)


class ProcedureCandidateGenerator:
    """
    CONSULT + EXECUTION generator for domain-specific procedures.

    Returns ``[]`` immediately when ``mode`` is ``WRAP_UP``.

    Otherwise calls ``get_procedures(user_id, signals.top_domain)``, passing
    ``None`` as the domain when ``signals.top_domain`` is ``None`` (which
    retrieves all procedures for the user).
    """

    def generate(
        self,
        store: "MemoryStore",
        signals: RoutingSignals,
        mode: Mode,
    ) -> list[MemoryItem]:
        if mode == Mode.WRAP_UP:
            return []
        # top_domain may be None — store.get_procedures handles None by returning all procedures
        return store.get_procedures(signals.user_id, signals.top_domain)


# ---------------------------------------------------------------------------
# Default generator list
# ---------------------------------------------------------------------------

DEFAULT_GENERATORS: list[CandidateGenerator] = [
    SessionCandidateGenerator(),
    RecentTurnsCandidateGenerator(),
    PreferenceCandidateGenerator(),
    ActiveRequestCandidateGenerator(),
    DomainFactCandidateGenerator(),
    ProcedureCandidateGenerator(),
]
