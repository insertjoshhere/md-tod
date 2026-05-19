"""
agent_memory — public API.

Exposes the three primary entry points for the md-tod memory routing framework:

- ``route_and_select``: run the full read pipeline and return a ContextSelection.
- ``RoutingSignals``: input struct from the dialogue framework.
- ``LocalMemoryStore``: concrete SQLite-backed memory store implementation.
"""

from agent_memory.router import route_and_select
from agent_memory.models import RoutingSignals
from agent_memory.store import LocalMemoryStore

__all__ = [
    "route_and_select",
    "RoutingSignals",
    "LocalMemoryStore",
]
