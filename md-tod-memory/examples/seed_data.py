"""
examples/seed_data.py — Seed an in-memory LocalTable with representative data.

Populates facts, preferences, a session summary, and turns across multiple
domains (billing, shipping) so that other example scripts have a realistic
store to query against.

Usage:
    python examples/seed_data.py

Exports:
    seed_store(table) — callable by other example scripts to reuse the same
                        seed data without re-running this file.
"""

from __future__ import annotations

from agent_memory.backends.sqlite import LocalTable
from agent_memory.store import LocalMemoryStore
from agent_memory.writer import MemoryWriter
from agent_memory.models import RoutingSignals

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

USER_ID = "user_demo_001"
SESSION_ID = "sess_demo_001"


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def seed_store(table: LocalTable) -> LocalMemoryStore:
    """
    Populate *table* with representative facts, preferences, a session
    summary, and turns across the billing and shipping domains.

    Returns a ``LocalMemoryStore`` wrapping the same table so callers can
    immediately query the seeded data.

    Args:
        table: An already-initialised ``LocalTable`` instance (in-memory or
               file-backed).

    Returns:
        ``LocalMemoryStore`` wrapping *table*.
    """
    writer = MemoryWriter(table)

    # ------------------------------------------------------------------
    # Billing domain signals (used for turn writes)
    # ------------------------------------------------------------------
    billing_signals = RoutingSignals(
        user_id=USER_ID,
        session_id=SESSION_ID,
        message="What is my current balance and how can I pay?",
        domain_candidates=[("billing", 0.95), ("account", 0.40)],
        intent_candidates=[("check_balance", 0.88), ("payment_inquiry", 0.72)],
        slot_candidates={
            "account_type": [("premium", 0.90), ("standard", 0.30)],
            "currency": "USD",
        },
    )

    # ------------------------------------------------------------------
    # Turn 1 — billing query with facts and session summary
    # ------------------------------------------------------------------
    writer.after_turn(
        user_id=USER_ID,
        session_id=SESSION_ID,
        assistant_response=(
            "Your current balance is $0.00. You can pay via credit card, "
            "bank transfer, or PayPal."
        ),
        signals=billing_signals,
        new_facts=[
            {
                "domain": "billing",
                "fact_id": "balance_policy",
                "summary": "Account balance resets to zero at the start of each billing cycle.",
                "intents": ["check_balance"],
                "tags": ["billing", "balance", "policy"],
                "confidence": 0.95,
                "priority": 2,
            },
            {
                "domain": "billing",
                "fact_id": "payment_methods",
                "summary": "Accepted payment methods: credit card, bank transfer, PayPal.",
                "intents": ["payment_inquiry", "make_payment"],
                "tags": ["billing", "payment"],
                "confidence": 0.99,
                "priority": 3,
                "pinned": True,
            },
            {
                "domain": "billing",
                "fact_id": "late_fee_policy",
                "summary": "A late fee of $15 is applied when payment is more than 10 days overdue.",
                "intents": ["payment_inquiry"],
                "tags": ["billing", "fees"],
                "confidence": 0.90,
                "priority": 1,
            },
        ],
        new_preferences=[
            {
                "key": "tone",
                "summary": "User prefers a friendly, conversational tone.",
                "group": "style",
                "confidence": 0.85,
            },
            {
                "key": "format",
                "summary": "User prefers bullet-point lists over long paragraphs.",
                "group": "style",
                "confidence": 0.80,
            },
        ],
        session_summary={
            "summary": (
                "User asked about account balance and payment options. "
                "Confirmed balance is $0.00 and listed accepted payment methods."
            ),
            "domain": "billing",
            "intents": ["check_balance", "payment_inquiry"],
        },
    )

    # ------------------------------------------------------------------
    # Shipping domain signals
    # ------------------------------------------------------------------
    shipping_signals = RoutingSignals(
        user_id=USER_ID,
        session_id=SESSION_ID,
        message="How long does standard shipping take?",
        domain_candidates=[("shipping", 0.92), ("logistics", 0.35)],
        intent_candidates=[("delivery_inquiry", 0.85)],
        slot_candidates={
            "shipping_tier": "standard",
            "destination": "domestic",
        },
    )

    # ------------------------------------------------------------------
    # Turn 2 — shipping query with facts
    # ------------------------------------------------------------------
    writer.after_turn(
        user_id=USER_ID,
        session_id=SESSION_ID,
        assistant_response=(
            "Standard shipping takes 5–7 business days for domestic orders. "
            "Express shipping is available for 2-day delivery."
        ),
        signals=shipping_signals,
        new_facts=[
            {
                "domain": "shipping",
                "fact_id": "standard_delivery_time",
                "summary": "Standard domestic shipping takes 5–7 business days.",
                "intents": ["delivery_inquiry"],
                "tags": ["shipping", "delivery", "standard"],
                "confidence": 0.97,
                "priority": 2,
            },
            {
                "domain": "shipping",
                "fact_id": "express_delivery_time",
                "summary": "Express shipping delivers within 2 business days for an additional fee.",
                "intents": ["delivery_inquiry", "upgrade_shipping"],
                "tags": ["shipping", "delivery", "express"],
                "confidence": 0.97,
                "priority": 2,
            },
            {
                "domain": "shipping",
                "fact_id": "international_delivery_time",
                "summary": "International shipping takes 10–21 business days depending on destination.",
                "intents": ["delivery_inquiry"],
                "tags": ["shipping", "delivery", "international"],
                "confidence": 0.88,
                "priority": 1,
            },
        ],
    )

    return LocalMemoryStore(table)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(store: LocalMemoryStore) -> None:
    """Print a human-readable summary of what was seeded."""
    facts_billing = store.get_facts(USER_ID, domain="billing")
    facts_shipping = store.get_facts(USER_ID, domain="shipping")
    preferences = store.get_preferences(USER_ID)
    session_summary = store.get_session_summary(USER_ID, SESSION_ID)
    recent_turns = store.get_recent_turns(USER_ID, SESSION_ID, n=10)

    print("=" * 60)
    print("Seed data summary")
    print("=" * 60)
    print(f"  User ID      : {USER_ID}")
    print(f"  Session ID   : {SESSION_ID}")
    print()
    print(f"  Facts (billing)  : {len(facts_billing)}")
    for f in facts_billing:
        print(f"    [{f.memory_id}] {f.summary[:60]}...")
    print()
    print(f"  Facts (shipping) : {len(facts_shipping)}")
    for f in facts_shipping:
        print(f"    [{f.memory_id}] {f.summary[:60]}...")
    print()
    print(f"  Preferences      : {len(preferences)}")
    for p in preferences:
        print(f"    [{p.memory_id}] {p.summary}")
    print()
    if session_summary:
        print(f"  Session summary  : {session_summary.summary[:80]}...")
    else:
        print("  Session summary  : (none)")
    print()
    print(f"  Recent turns     : {len(recent_turns)}")
    for t in recent_turns:
        direction = "A" if t.memory_id.endswith("A") else "U"
        print(f"    [{direction}] {t.summary[:70]}")
    print("=" * 60)
    print("Seeding succeeded.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    table = LocalTable("memory", db_path=":memory:")
    store = seed_store(table)
    _print_summary(store)
