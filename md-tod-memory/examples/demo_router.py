"""
examples/demo_router.py — Demonstrate the md-tod router with seeded data.

Seeds an in-memory LocalTable using ``seed_store`` from ``seed_data.py``,
then calls ``route_and_select`` with a representative billing query and
prints the resulting ``context_pack`` and a ``retrieval_log`` summary.

Usage (from workspace root):
    python examples/demo_router.py

Or with PYTHONPATH:
    PYTHONPATH=. python examples/demo_router.py
"""

from __future__ import annotations

import json
import sys
import os

# ---------------------------------------------------------------------------
# Ensure the workspace root is on sys.path so that ``agent_memory`` and
# ``examples`` are importable regardless of the working directory.
# ---------------------------------------------------------------------------
_WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from agent_memory.backends.sqlite import LocalTable
from agent_memory.models import RoutingSignals
from agent_memory import route_and_select, LocalMemoryStore

from examples.seed_data import seed_store


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------
    # Step 1: Create an in-memory LocalTable and seed it
    # ------------------------------------------------------------------
    table = LocalTable("memory", db_path=":memory:")
    store: LocalMemoryStore = seed_store(table)

    print("=" * 60)
    print("demo_router.py — md-tod router demo")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Step 2: Build RoutingSignals for a billing query
    # ------------------------------------------------------------------
    signals = RoutingSignals(
        user_id="user_demo_001",
        session_id="sess_demo_001",
        message="I need help understanding my invoice and payment options.",
        domain_candidates=[("billing", 0.93), ("account", 0.38)],
        intent_candidates=[("payment_inquiry", 0.85), ("check_balance", 0.70)],
        slot_candidates={
            "account_type": [("premium", 0.88), ("standard", 0.25)],
            "currency": "USD",
        },
        active_request_id=None,
    )

    print(f"Query  : {signals.message!r}")
    print(f"Domain : {signals.top_domain}")
    print(f"Intent : {signals.top_intent}")
    print(f"Slots  : {signals.resolved_slots}")
    print()

    # ------------------------------------------------------------------
    # Step 3: Call route_and_select
    # ------------------------------------------------------------------
    result = route_and_select(signals, store)

    # ------------------------------------------------------------------
    # Step 4: Print context_pack in a readable format
    # ------------------------------------------------------------------
    print("-" * 60)
    print("context_pack")
    print("-" * 60)
    print(json.dumps(result.context_pack, indent=2))
    print()

    # ------------------------------------------------------------------
    # Step 5: Print retrieval_log summary
    # ------------------------------------------------------------------
    log = result.retrieval_log
    print("-" * 60)
    print("retrieval_log summary")
    print("-" * 60)
    print(f"  mode             : {log.mode.value}")
    print(f"  candidates_count : {log.candidates_count}")
    print(f"  rejected count   : {len(log.rejected)}")
    print(f"  scored count     : {len(log.scored)}")
    print(f"  selected count   : {len(log.selected)}")
    print(f"  token_budget_used: {log.token_budget_used} / {log.token_budget_total}")
    print()

    if log.rejected:
        print("  Rejected items:")
        for r in log.rejected:
            print(f"    [{r.reason_code}] {r.memory_id} — {r.details}")
        print()

    print("=" * 60)
    print("Demo completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
