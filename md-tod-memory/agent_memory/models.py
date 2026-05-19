"""
Data models for the md-tod agent_memory pipeline.

All dataclasses and enums that flow through the pipeline:
candidate generation → hard gates → weighted scoring → quota/budget enforcement → context pack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class MemoryType(Enum):
    FACT = "fact"
    PROCEDURE = "procedure"
    PREFERENCE = "preference"
    SESSION = "session"
    TURN = "turn"
    REASONING_STATE = "reasoning_state"
    REASONING_STEP = "reasoning_step"


class Mode(Enum):
    EXECUTION = "execution"
    CONSULT = "consult"
    WRAP_UP = "wrap_up"


# ---------------------------------------------------------------------------
# SlotCondition
# ---------------------------------------------------------------------------

@dataclass
class SlotCondition:
    """Set-membership check applied to a resolved slot value."""

    operator: str        # "in" | "not_in"
    values: list[str]

    def satisfied_by(self, slot_value: str | None) -> bool:
        """
        Evaluate the condition against a resolved slot value.

        - None (unresolved slot) always returns True.
        - "in"     → slot_value in self.values
        - "not_in" → slot_value not in self.values
        - Any other operator raises ValueError.
        """
        if slot_value is None:
            return True
        if self.operator == "in":
            return slot_value in self.values
        if self.operator == "not_in":
            return slot_value not in self.values
        raise ValueError(
            f"Unrecognized SlotCondition operator: {self.operator!r}. "
            "Expected 'in' or 'not_in'."
        )


# ---------------------------------------------------------------------------
# MemoryItem
# ---------------------------------------------------------------------------

@dataclass
class MemoryItem:
    """Universal data unit flowing through the pipeline."""

    # Identity
    memory_id: str
    memory_type: MemoryType

    # Content
    summary: str
    payload: dict

    # Applicability metadata
    domain: str | None
    intents: list[str]
    tags: list[str]
    slot_conditions: dict[str, SlotCondition]
    provides: list[str]
    requires: list[str]

    # Scoring hints
    confidence: float
    pinned: bool
    priority: int
    version: int
    superseded_by: str | None

    # Lifecycle
    last_accessed_at: str | None
    access_count: int
    expires_at: str | None
    ttl_seconds: int | None


# ---------------------------------------------------------------------------
# RoutingSignals
# ---------------------------------------------------------------------------

@dataclass
class RoutingSignals:
    """Input struct from the dialogue framework."""

    user_id: str
    session_id: str
    message: str
    domain_candidates: list[tuple[str, float]]   # [(name, score), ...] sorted desc
    intent_candidates: list[tuple[str, float]]   # [(name, score), ...] sorted desc
    slot_candidates: dict[str, str | None | list[tuple[str, float]]]
    active_request_id: str | None = None

    @property
    def top_domain(self) -> str | None:
        """Return the name of the highest-scored domain candidate, or None."""
        if not self.domain_candidates:
            return None
        return self.domain_candidates[0][0]

    @property
    def top_intent(self) -> str | None:
        """Return the name of the highest-scored intent candidate, or None."""
        if not self.intent_candidates:
            return None
        return self.intent_candidates[0][0]

    @property
    def resolved_slots(self) -> dict[str, str]:
        """
        Flatten slot_candidates into a plain str→str mapping.

        - String values are kept as-is.
        - List entries: select the entry with the highest confidence score;
          ties are broken by first occurrence (stable sort).
        - None values are excluded.
        """
        result: dict[str, str] = {}
        for slot_name, value in self.slot_candidates.items():
            if value is None:
                continue
            if isinstance(value, str):
                result[slot_name] = value
            elif isinstance(value, list):
                if not value:
                    continue
                # Select highest-confidence entry; ties → first occurrence (stable)
                best_name, best_score = value[0]
                for name, score in value[1:]:
                    if score > best_score:
                        best_name = name
                        best_score = score
                result[slot_name] = best_name
        return result


# ---------------------------------------------------------------------------
# Scoring dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ScoreBreakdown:
    """Per-dimension score components for a single MemoryItem."""

    domain_score: float = 0.0
    intent_score: float = 0.0
    slot_score: float = 0.0
    step_match_score: float = 0.0
    confidence_score: float = 0.0
    recency_score: float = 0.0
    pinned_score: float = 0.0
    superseded_penalty: float = 0.0


@dataclass
class ScoredItem:
    """A MemoryItem paired with its total score and ScoreBreakdown."""

    item: MemoryItem
    score: float
    breakdown: ScoreBreakdown


@dataclass
class ScoringPolicy:
    """Configuration for the scorer and packer."""

    weights: dict[str, float]
    quotas: dict[MemoryType, int]
    preference_groups: dict[str, str]
    token_budget: int
    hard_gate_superseded: bool
    hard_gate_slot_condition: bool
    hard_gate_ttl_expired: bool
    min_score_threshold: float


# ---------------------------------------------------------------------------
# Rejection / audit dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RejectedItem:
    """A record of a MemoryItem that failed a hard gate."""

    memory_id: str
    reason_code: str   # "SUPERSEDED" | "SLOT_CONDITION" | "TTL_EXPIRED"
    details: str


@dataclass
class RetrievalLog:
    """Full audit trail of a single retrieval."""

    mode: Mode
    signals_summary: dict
    candidates_count: int
    rejected: list[RejectedItem]
    scored: list[ScoredItem]
    selected: list[ScoredItem]
    token_budget_used: int
    token_budget_total: int


@dataclass
class ContextSelection:
    """Router output: assembled context pack plus full audit trail."""

    selected_items: list[ScoredItem]
    context_pack: dict
    retrieval_log: RetrievalLog
    mode: Mode


# ---------------------------------------------------------------------------
# Write path dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WriteOp:
    """A single record of one put_item or delete_item call."""

    pk: str
    sk: str
    memory_type: MemoryType
    action: str   # "put" | "delete"


@dataclass
class WriteResult:
    """Audit trail of a single after_turn call."""

    ops: list[WriteOp]


# ---------------------------------------------------------------------------
# DEFAULT_POLICY
# ---------------------------------------------------------------------------

DEFAULT_POLICY = ScoringPolicy(
    weights={
        "domain_exact": 6.0,
        "domain_partial": 3.0,
        "intent": 4.0,
        "slot_per_match": 4.0,
        "slot_cap": 3,            # max slot matches counted (stored as float-compatible int)
        "step_match": 5.0,
        "confidence_high": 2.0,   # confidence >= 0.8
        "confidence_mid": 1.0,    # confidence >= 0.5
        "recency": 1.0,
        "pinned": 2.0,
        "superseded_penalty": -5.0,
    },
    quotas={
        MemoryType.FACT: 6,
        MemoryType.PROCEDURE: 2,
        MemoryType.PREFERENCE: 3,
        MemoryType.SESSION: 1,
        MemoryType.TURN: 10,
        MemoryType.REASONING_STATE: 1,
        MemoryType.REASONING_STEP: 3,
    },
    preference_groups={
        "tone": "style",
        "verbosity": "style",
        "format": "style",
    },
    token_budget=2500,
    hard_gate_superseded=True,
    hard_gate_slot_condition=True,
    hard_gate_ttl_expired=True,
    min_score_threshold=0.0,
)
