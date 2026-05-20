# md-tod
A highly scalable conversational framework capable of managing state, context switches, and slot-filling across completely distinct business domains (e.g., shifting seamlessly from billing questions to technical account configuration mid-sentence).

## Summary
md-tod is a production-grade, type-safe Python framework designed to handle complex, multi-turn human conversations that span across multiple distinct business domains. Unlike brittle, single-prompt agent loops that degrade when a user switches context, md-tod uses a centralized, deterministic session state machine combined with modular, isolated intent routers to ensure context preservation, robust slot-filling, and graceful domain transitions.

## Project Goals & Technical Scope
The core technical objective of this repository is to decouple conversation state from the LLM's raw context window, enforcing structural constraints on text APIs. The repository covers:

* Abstract Intent Routing: State-machine architecture that calculates semantic intent velocity and seamlessly moves users between independent domain controllers.

* Hierarchical Slot-Filling Controllers: Deterministic token extraction and tracking against strictly typed Pydantic data schemas.

* Context Preservation & Resumption: Mechanisms to pause a low-priority conversational track, spin up a high-priority sub-dialogue, and resume the original tree without losing state or duplicating queries.

* Session State Serialization: Complete thread state serialization to enable stateless backend scaling across distributed databases.

## Architecture
https://drive.google.com/file/d/12FQowDdNgVbTpSI_WYwWt5BzfRHXOe6L/view?usp=sharing

## Business & Application Context
This framework is built for high-touch, multi-vertical digital storefronts, enterprise customer experience (CX) platforms, and omni-channel booking systems where user journeys are naturally non-linear. In a production deployment, it prevents user attrition and cart abandonment caused by rigid chat interfaces. For instance, when a customer mid-way through a high-value transactions suddenly pivots to audit their loyalty point balance, verify baggage weight restrictions, or alter corporate billing credentials, the framework treats these detours as nested sub-dialogues. It fulfills the edge request and immediately returns the user to the exact step of their primary transaction checkout funnel, maintaining all previously extracted payload tokens without requiring the user to repeat themselves.

---

## Components

### `md-tod-memory` — Deterministic Memory Routing

Located in `md-tod-memory/`, this is the first implemented component of the framework. It replaces the naive "dump all memory into the prompt" pattern with a structured pipeline that selects only relevant memory items per turn, enforces token budgets, and produces auditable retrieval decisions.

The component sits between a dialogue classifier and an LLM call. It never calls an LLM — all logic is rule-based and deterministic.

**Tech stack:** Python 3.10+, single runtime dependency (`tiktoken`), SQLite storage, setuptools packaging.

#### How it works

Each turn runs two paths:

```
READ:  RoutingSignals → Candidate Generation → Hard Gates → Scoring → Selection → Context Pack → LLM
WRITE: LLM response  → MemoryWriter → SQLite store
```

**Three memory types** stored with composite `(user_id, sk)` keys:

| Category | SK Pattern | TTL |
|---|---|---|
| Long-Term Fact | `LTM#FACT#{domain}#{id}` | 6 months |
| Long-Term Procedure | `LTM#PROC#{domain}#{id}` | 6 months |
| Long-Term Preference | `LTM#PREF#{key}` | 6 months |
| Session Summary | `SESS#{session_id}#SUMMARY` | 3 days |
| Turn | `SESS#{session_id}#TURN#{timestamp}{U\|A}` | 24 hours |
| Reasoning State | `REQ#{request_id}#META` | 1 hour |
| Reasoning Step | `REQ#{request_id}#STEP#{n:04d}` | 1 hour |

**Three operating modes** that control which memory types are retrieved:

- `EXECUTION` — active plan in progress; includes reasoning state and steps
- `CONSULT` (default) — user asking a question; includes facts, procedures, preferences, turns, session
- `WRAP_UP` — user saying goodbye; includes session summary, preferences, turns only

**Scoring** is a deterministic weighted sum with hard gates applied first:

```
score = domain(+6/+3) + intent(+4) + slot(+4×, cap 3) + step_match(+5)
      + confidence(+2/+1) + recency(+1) + pinned(+2) + superseded_penalty(−5)
```

Hard gates (binary reject before scoring): `SUPERSEDED`, `SLOT_CONDITION`, `TTL_EXPIRED`.

**Token budget** defaults to 2500 tokens. Items are greedily selected by score until the budget is exhausted, with per-type quotas (FACT=6, PROCEDURE=2, PREFERENCE=3, SESSION=1, TURN=10, REASONING_STATE=1, REASONING_STEP=3).

#### Quick start

```python
from agent_memory import route_and_select, RoutingSignals, LocalMemoryStore
from agent_memory.writer import MemoryWriter
from agent_memory.backends.sqlite import LocalTable

table = LocalTable("memory", db_path=":memory:")
store = LocalMemoryStore(table)
writer = MemoryWriter(table)

signals = RoutingSignals(
    user_id="U1",
    session_id="s1",
    message="What is my account balance?",
    domain_candidates=[("billing", 0.9)],
    intent_candidates=[("check_balance", 0.8)],
    slot_candidates={"account_type": "premium"},
)

# Cold start — no items in store
result = route_and_select(signals, store)
assert result.context_pack["mode"] == "consult"
assert len(result.selected_items) == 0

# Write a fact after the first turn
writer.after_turn(
    user_id="U1",
    session_id="s1",
    assistant_response="Your balance is $0.00.",
    signals=signals,
    new_facts=[{
        "domain": "billing",
        "fact_id": "balance_policy",
        "summary": "Account balance resets to zero at the start of each billing cycle.",
        "intents": ["check_balance"],
        "tags": ["billing", "balance"],
        "confidence": 0.95,
    }],
)

# The fact now appears in the next retrieval
result = route_and_select(signals, store)
assert len(result.selected_items) > 0
assert any(s.item.memory_id == "LTM#FACT#billing#balance_policy" for s in result.selected_items)
```

#### Installation

```bash
cd md-tod-memory
pip install -e .
```

#### Examples

```bash
cd md-tod-memory
python examples/seed_data.py       # populate store with sample data
python examples/demo_router.py     # run the read path and print context pack
python examples/demo_turn_loop.py  # full read/write cycle with mode transitions
```

#### Package structure

```
md-tod-memory/
├── agent_memory/
│   ├── __init__.py          # public API: route_and_select, RoutingSignals, LocalMemoryStore
│   ├── models.py            # all dataclasses and enums
│   ├── store.py             # MemoryStore protocol + LocalMemoryStore
│   ├── candidates.py        # 6 candidate generators
│   ├── scorer.py            # hard gates + weighted scoring
│   ├── packer.py            # quota enforcement, token budget, context assembly
│   ├── router.py            # route_and_select orchestrator
│   ├── writer.py            # MemoryWriter.after_turn
│   └── backends/
│       └── sqlite.py        # LocalTable: SQLite PK/SK store
├── examples/
│   ├── seed_data.py
│   ├── demo_router.py
│   └── demo_turn_loop.py
└── pyproject.toml
```
