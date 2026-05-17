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

## Business & Application Context
This framework is built for high-touch, multi-vertical digital storefronts, enterprise customer experience (CX) platforms, and omni-channel booking systems where user journeys are naturally non-linear. In a production deployment, it prevents user attrition and cart abandonment caused by rigid chat interfaces. For instance, when a customer mid-way through a high-value transactions suddenly pivots to audit their loyalty point balance, verify baggage weight restrictions, or alter corporate billing credentials, the framework treats these detours as nested sub-dialogues. It fulfills the edge request and immediately returns the user to the exact step of their primary transaction checkout funnel, maintaining all previously extracted payload tokens without requiring the user to repeat themselves.
