A deterministic memory routing and context assembly framework for task-oriented dialogue (TOD) systems. It replaces the naive "dump all memory into the prompt" pattern w/ a structured pipeline that selects only relevant memory items per turn, enforces token budgets, and produces auditable retrieval decisions. 

No LLM calls inside the framework. All logic is rule-based and deterministic. 

## Tech Stack
- Python
- Single dependency: 'tiktoken' (for token counting)
- SQLite as the local storage backend (DynamoDB-style PK/SK composite keys)
- Setuptools for packaging

## Project Structure
agent_memory/
- __init__.py # Public API exports
- models.py # All dataclasses and enums
- store.py # MemoryStore protocol + LocalMemoryStore
- candidates.py # 6 candidate generators (broad recall)
- scorer.py # Hard gates + weighted scoring
- packer.py # Quota enforcement, token budget, context assembly
- router.py # Top-level orchestrator (route_and_select)
- writer.py # Rule-based persistence after each turn
- backends/sqlite.py # LocalTable: SQLite PK/SK store

examples/
- seed_data.py # Populate store with sample data
- demo_router.py # Run the read path
- demo_turn_loop.py # Full read/write cycle
pyproject.toml

## Core Concepts

### Three Memory Types
| Type | SK Pattern | Default TTL | Purpose | 
| Long-Term Facts | 'LTM#FACT#{domain}#{id}' | 6 months | Durable domain knowledge | 
| Long-Term Procedures | 'LTM#PROC#{domain}#{id}' | 6 months | Step-by-step playbooks | 
| Long-Term Preferences | 'LTM#PREF#{key}' | 6 months | User preferences (tone, format) | 
| Session Summary | 'SESS#{session_id}#SUMMARY' | 3 days | Compressed session state | 
| Turns | 'SESS#{session_id}#TURN#{timestamp}{U\|A}' | 24 hours | Raw messages | 
| Reasoning State | 'REQ#{request_id}#META' | 1 hour | Active plan scratchpad | 
| Reasoning Steps | 'REQ#{request_id}#STEP#{n:04d}' | 1 hour | Completed plan steps | 

### Three Operating Modes

- Execution: Active plan in progress --> include everything include reasoning state/steps
- Consult (default): User asking a question --> facts, procedures, preferences, turns, session
- Wrap-up: User saying goodbye --> session summary, preferences, turns only

### The Pipeline (Each Turn)
```
READ: signals -> Candidate Generation -> Hard Gates -> Scoring -> Selection -> Context Pack -> LLM
WRITE: LLM response -> Writer -> Store
```
## How to Replicate
### 1. Storage Backend ('backends/sqlite.py')

Implement a LocalTable class with: 
- __init__(table_name, db_path) - creates SQLite table with (pk TEXT, sk TEXT, data TEXT JSON) composite primary key
- put_item(pk, sk, **attrs)' - INSERT or REPLACE, stores attrs as JSON
- get_item(pk, sk) -> dict | None - exact lookup
- query(pk, sk_prefix) -> list[dict] - prefix scan using 'sk LIKE {prefix}%
- delete_item(pk, sk) - delete by composite key

Always inject 'pk' and 'sk' back into returned dicts. 

### 2. Data Models (models.py)

Define these dataclasses/enums:
- MemoryType enum: FACT, PROCEDURE, PREFERENCE, SESSION, TURN, REASONING_STATE, REASONING_STEP
- Mode enum: EXECUTION, CONSULT, WRAP_UP
- SlotCondition(operator, values) - set membership check (satisfied_by(slot_value) returns True if value is in the allowed set)
- MemoryItem - the universal unit with: memory_id, memory_type, summary, payload, domain, intents, tags, slot_conditions, provides, requires, confidence, pinned, priority, version, superseded_by, last_accessed_at, access_count, expires_at, ttl_seconds
- RoutingSignals - input from the dialogue framework: user_id, session_id, message, domain_candidates (list of (name, score) tuples), intent_candidates, slot_candidates (flexible: str, None, or list of (value, confidence)), active_request_id. Properties: top_domain, top_intent, resolved_slots
- ScoreBreakdown - transparent scoring: domain score, intent_score, slot_score
- ScoredItem(item, score, breakdown)
- ScoringPolicy - all weights, quotas, thresholds, preference_groups, token budget, hard gate toggles
- RejectedItem(memory_id, reason_code, details)
- RetrievalLog - full audit trail
- ContextSelection(selected_items, context_pack, retrieval_log, mode) - the router's output. 

### 3. Store Protocol (store.py)

Define a MemoryStore protocol with methods: 
- get_session_summary(user_id, session_id) -> MemoryItem | None
- get_recent_turns(user_id, session_id, n=3) -> list[MemoryItem]
- get_reasoning_state(user_id, request_id) -> MemoryItem | None
- get_reasoning_steps(user_id, request_id) -> list[MemoryItem]
- get_facts(user_id, domain=None) -> list[MemoryItem]
- get_procedures(user_id, domain=None) -> list[MemoryItem]
- get_preferences(user_id) -> list[MemoryItem]

Implement LocalMemoryStore that wraps LocalTable and converts raw dicts to MemoryItem objects (parsing slot_conditions from JSON, mapping subtype strings to MemoryType enums).

### 4. Candidate Generators (candidates.py)

Six generators, each with a 'generate(store, signals, mode) -> list[MemoryItem] method: 
| Generator | Query | When Active | 
| SessionCandidateGenerator | 'SESS#{session_id}#SUMMARY | Always | 
| RecentTurnsCandidateGenerator | 'SESS#{session_id}#TURN# (last N) | Always | 
| ActiveRequestCandidateGenerator | 'REQ#{request_id}#META' + 'REQ#{request_id}#STEP#' | Execution mode only | 
| DomainFactCandidateGenerator | 'LTM#FACT#{domain}#' or 'LTM#FACT#' | Consult + Execution | 
| ProcedureCandidateGenerator | 'LTM#PROC#{domain}#' or 'LTM#PROC#' | Consult + Execution | 
| PreferenceCandidateGenerator | 'LTM#PREF# | Always | 

Export a 'DEFAULT_GENERATORS' list with instances of all six. 

### 5. Scorer (scorer.py)

Hard Gates (binary reject, evaluated sequentially):
1. HARD_GATE_SUPERSEDED - reject if 'item.supserseded_by' is set
2. HARD_GATE_SLOT_CONDITION - reject if resolved slot contradicts item's slot_conditions (unresolved slots pass)
3. HARD_GATE_TTL_EXPIRED - reject if 'item.expires_at < now_utc'

Scoring (weighted sum): 
```
score = domain(+6/+3) + intent(+4) + slot(+4 per match, cap 3) + step_match(+5) + confidence(+2/+1) + recency(+1) + pinned(+2) + superseded_penalty(-5)
```

Also implement 'build_reasons(breakdown) -> list[str]' and 'build_why_included(breakdown) -> str' for audit/display

### 6. Packer (packer.py)

Token estimation: Use tiktoken 'cl100k_base' encoding + 10 overhead. Fallback: 'len(text) // 4 + 20'. 

Selection (select_with_quotas): 
1. sort: pinned desc -> priority desc -> score desc -> confidence desc -> memory_id asc (deterministic) 
2. Per-type quotas: FACT=6, PROCEDURE=2, PREFERENCE=3, SESSION=1, TURN=10, REASONING_STATE=1 (exec only), REASONING_STEP=3 (exec only)
3. Preference group dedup: group preferences by category (e.g., "tone" -> "style"), max 1 per group
4. Global token budget: 2500 tokens default

Context Pack Assembly (pack_context):
Build a JSON dict with sections: tod (domain/intent/slots header), 'mode', 'preferences', 'session_state', 'recent_turns', 'facts', 'procedures', 'working_memory', 'reasoning_steps'. Each entry includes id, summary, score, why_included, provenance. Omit empty sections. 

### 7. Router (router.py)

The orchestrator 'route_and_select(signals, store, policy?, generators?)': 
1. decide_mode - check active_request_id + reasoning state + intent keywords
2. Get 'current_step_requires' from reasoning state payload (execution mode only)
3. Run all generators -> collect candidates
4. Deduplicate by memory_id
5. Apply hard gates -> split into gated + rejected
6. Score each gated item
7. Filter reasoning steps to relevant ones (execution mode)
8. select_with_quotas -> apply budgets
9. pack_context -> assemble JSON
10. Build 'RetrievalLog' -> return ContextSelection

### 8. Writer (writer.py)

MemoryWriter(table, ttl_long_term?, ttl_session?, ttl_turn?, ttl_reasoning?)

Main method: after_turn(user_id, session_id, signals, assistant_response, new_facts?, new_preferences?, reasoning_state?, reasoning_step?, session_summary?, store_turns?):
1. Validate all inputs upfront (fail-fast, no partial writes)
2. Write user + assistant turns (SK: 'SESS#{session_id}#TURN#{timestamp}{U|A}')
3. Write/overwrite session summary(SK: 'SESS#{session_id}#SUMMARY')
4. Write facts if provided (SK: 'LTM#FACT#{domain}#{fact_id}')
5. Write preferences if provided (SK: LTM#PREF#{key})
6. Write reasoning state if provided (SK: REQ#{request_id}#META)
7. Write reasoning step if provided (SK: REQ#{request_id}#STEP#{index:04d})

TTL logic: explicit ttl_seconds > pinned (no expiry) > category default. Compute 'expires_at' as ISO timestamp.

Return 'WriteResult' with list of 'WriteOp' records for audit. 

## Key Design Decisions

1. No embeddings, no vector search - retrieval is prefix-based on structured keys. Scoring is a deterministic weighted sum. 
2. Applicability metadata on items - each memory item carries domain, intents, tags, slot_conditions, provides/requires. This is the "tagging DSL" that enables precision without ML. 
3. Hard gates before scoring - invalid items never reach the scorer. This guarantees outdated/irrelevant items are excluded. 
4. Full audit trail - every retrieval produces a log showing what was generated, rejected, scored, selected, and cut. 
5. Mode-aware - the system adapts what it retrieves based on whether a plan is active, the user is asking a question, or wrapping up. 
6. Token budget enforcement - the context pack is bounded. Items are greedily selected by score until the budget is exhausted. 
7. The framework never calls an LLM - it sits between your dialogue classifier and your LLM call, providing the right context. 

## Minimal Reproduction Test

After implementing, this should work: 
```
from agent_memory import route_and_select, RoutingSignals, LocalMemoryStore
from agent_memory.writer import MemoryWriter
from agent_memory.backends import LocalTable

table = LocalTable("Test", db_path=":memory:")
store = LocalMemoryStore(table)
writer = MemoryWriter(table)

signals = RoutingSignals(
    user_id="U1", session_id="s1", message="test",
    domain_candidates=[("D1", 0.9)],
    intent_candidates=[("I1), 0.8],
    slot_candidates={},
)

# Cold start - no items
result = route_and_select(signals, store)
assert result.context_pack["made"] == "consult"
assert len(result.selected_items) == 0

# Write a fact
writer.after_turn("U1", "s1", signals, "response", new_facts=[{
    "domain": "D1", "fact_id": "f1", "summary": "Test fact.", "intents": ["I1"], "tags": [], "confidence": 0.95,
}])

# Now the fact should appear
result = route_and_select(signals, store)
assert len(result.selected_items) > 0
assert any(s.item.memory_id == "LTM#FACT#D1#f1" for s in result.selected_items)

```