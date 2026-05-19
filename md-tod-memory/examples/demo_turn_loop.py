"""
examples/demo_turn_loop.py — Demonstrate a full read/write cycle with mode transitions.

This script walks through the complete agent_memory pipeline:

  1. Cold start  — empty store, route_and_select returns no items
  2. Write turn  — persist a fact via after_turn
  3. Route again — the fact now appears in selected_items
  4. EXECUTION   — write a reasoning_state, route with active_request_id
  5. WRAP_UP     — route with a goodbye message; no FACT items in selection

Usage:
    python examples/demo_turn_loop.py

Exit code 0 on success; raises SystemExit(1) on any assertion failure.
"""

from __future__ import annotations

import sys

from agent_memory.backends.sqlite import LocalTable
from agent_memory.models import Mode, MemoryType, RoutingSignals
from agent_memory.store import LocalMemoryStore
from agent_memory.writer import MemoryWriter
from agent_memory.router import route_and_select


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

USER_ID = "user_demo_loop"
SESSION_ID = "sess_demo_loop"
REQUEST_ID = "req_demo_001"

DOMAIN = "billing"
INTENT = "check_balance"
FACT_ID = "balance_policy"
FACT_SUMMARY = "Account balance resets to zero at the start of each billing cycle."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signals(
    message: str,
    active_request_id: str | None = None,
) -> RoutingSignals:
    """Build a RoutingSignals for the billing/check_balance domain."""
    return RoutingSignals(
        user_id=USER_ID,
        session_id=SESSION_ID,
        message=message,
        domain_candidates=[(DOMAIN, 0.95)],
        intent_candidates=[(INTENT, 0.90)],
        slot_candidates={},
        active_request_id=active_request_id,
    )


def _selected_ids(result) -> set[str]:
    """Return the set of memory_ids from selected_items."""
    return {si.item.memory_id for si in result.selected_items}


def _selected_types(result) -> set[MemoryType]:
    """Return the set of MemoryTypes from selected_items."""
    return {si.item.memory_type for si in result.selected_items}


def _assert(condition: bool, message: str) -> None:
    """Fail fast with a clear message if condition is False."""
    if not condition:
        print(f"  FAIL: {message}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Demo steps
# ---------------------------------------------------------------------------

def step1_cold_start(store: LocalMemoryStore) -> None:
    """Cold start: empty store → route_and_select returns no selected items."""
    print("Step 1: Cold start — empty store")
    signals = _make_signals("What is my balance?")
    result = route_and_select(signals, store)

    _assert(result.mode == Mode.CONSULT, f"Expected CONSULT mode, got {result.mode}")
    _assert(
        len(result.selected_items) == 0,
        f"Expected 0 selected items on cold start, got {len(result.selected_items)}",
    )
    print(f"  mode            : {result.mode.value}")
    print(f"  selected_items  : {len(result.selected_items)} (expected 0)")
    print("  OK\n")


def step2_write_fact(writer: MemoryWriter) -> None:
    """Write a turn and a fact via after_turn."""
    print("Step 2: Write turn + fact via after_turn")
    signals = _make_signals("What is my balance?")
    result = writer.after_turn(
        user_id=USER_ID,
        session_id=SESSION_ID,
        assistant_response="Your balance is $0.00.",
        signals=signals,
        new_facts=[
            {
                "domain": DOMAIN,
                "fact_id": FACT_ID,
                "summary": FACT_SUMMARY,
                "intents": [INTENT],
                "tags": [DOMAIN, "balance", "policy"],
                "confidence": 0.95,
                "priority": 2,
            }
        ],
    )

    # Expect at least 2 ops (user turn + assistant turn) + 1 fact = 3
    _assert(len(result.ops) >= 3, f"Expected >= 3 WriteOps, got {len(result.ops)}")
    print(f"  WriteOps written: {len(result.ops)}")
    for op in result.ops:
        print(f"    [{op.memory_type.value}] {op.sk}")
    print("  OK\n")


def step3_route_after_write(store: LocalMemoryStore) -> None:
    """Route again: the fact written in step 2 must appear in selected_items."""
    print("Step 3: Route again — fact should appear in selected_items")
    signals = _make_signals("What is my balance?")
    result = route_and_select(signals, store)

    _assert(result.mode == Mode.CONSULT, f"Expected CONSULT mode, got {result.mode}")

    # The fact SK is LTM#FACT#billing#balance_policy
    fact_sk = f"LTM#FACT#{DOMAIN}#{FACT_ID}"
    ids = _selected_ids(result)
    _assert(
        fact_sk in ids,
        f"Expected fact {fact_sk!r} in selected_items, got: {ids}",
    )
    print(f"  mode            : {result.mode.value}")
    print(f"  selected_items  : {len(result.selected_items)}")
    print(f"  fact present    : {fact_sk in ids}")
    print("  OK\n")


def step4_execution_mode(writer: MemoryWriter, store: LocalMemoryStore) -> None:
    """Transition to EXECUTION: write reasoning_state, route with active_request_id."""
    print("Step 4: EXECUTION mode — write reasoning_state, route with active_request_id")

    # Write a reasoning state for REQUEST_ID
    writer.after_turn(
        user_id=USER_ID,
        session_id=SESSION_ID,
        assistant_response="Analysing your balance inquiry.",
        reasoning_state={
            "request_id": REQUEST_ID,
            "summary": "Reasoning: checking balance for billing domain.",
            "requires": [],
            "provides": [],
        },
    )

    # Route with active_request_id set → should trigger EXECUTION mode
    signals = _make_signals(
        "What is my balance?",
        active_request_id=REQUEST_ID,
    )
    result = route_and_select(signals, store)

    _assert(
        result.mode == Mode.EXECUTION,
        f"Expected EXECUTION mode, got {result.mode}",
    )

    # The reasoning state must appear in selected_items
    reasoning_sk = f"REQ#{REQUEST_ID}#META"
    ids = _selected_ids(result)
    _assert(
        reasoning_sk in ids,
        f"Expected reasoning state {reasoning_sk!r} in selected_items, got: {ids}",
    )

    # context_pack must contain a working_memory section (REASONING_STATE)
    _assert(
        "working_memory" in result.context_pack,
        f"Expected 'working_memory' in context_pack, keys: {list(result.context_pack.keys())}",
    )

    print(f"  mode                  : {result.mode.value}")
    print(f"  selected_items        : {len(result.selected_items)}")
    print(f"  reasoning_state found : {reasoning_sk in ids}")
    print(f"  context_pack keys     : {list(result.context_pack.keys())}")
    print("  OK\n")


def step5_wrap_up_mode(store: LocalMemoryStore) -> None:
    """Transition to WRAP_UP: goodbye message → no FACT items in selected_items."""
    print("Step 5: WRAP_UP mode — goodbye message, no FACT items in selection")

    signals = _make_signals("Thanks, goodbye!")
    result = route_and_select(signals, store)

    _assert(
        result.mode == Mode.WRAP_UP,
        f"Expected WRAP_UP mode, got {result.mode}",
    )

    types = _selected_types(result)
    _assert(
        MemoryType.FACT not in types,
        f"Expected no FACT items in WRAP_UP selection, got types: {types}",
    )
    _assert(
        MemoryType.PROCEDURE not in types,
        f"Expected no PROCEDURE items in WRAP_UP selection, got types: {types}",
    )

    print(f"  mode            : {result.mode.value}")
    print(f"  selected_items  : {len(result.selected_items)}")
    print(f"  item types      : {[t.value for t in types]}")
    print(f"  FACT present    : {MemoryType.FACT in types} (expected False)")
    print("  OK\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("demo_turn_loop.py — full read/write cycle + mode transitions")
    print("=" * 60)
    print()

    # Shared in-memory SQLite store
    table = LocalTable("memory", db_path=":memory:")
    store = LocalMemoryStore(table)
    writer = MemoryWriter(table)

    step1_cold_start(store)
    step2_write_fact(writer)
    step3_route_after_write(store)
    step4_execution_mode(writer, store)
    step5_wrap_up_mode(store)

    print("=" * 60)
    print("All steps passed. Exit code 0.")
    print("=" * 60)


if __name__ == "__main__":
    main()
