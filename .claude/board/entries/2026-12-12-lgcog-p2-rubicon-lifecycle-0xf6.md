# 2026-12-12 — LG-COG-001 P2: the Rubicon lifecycle at `0xFFFF :: 0xF6__`, and the cold teacher boundary

**Status:** VERIFIED-IN-CODE (DT64 registration, boundary) · TEST-PINNED (12 tests, 5 disable runs red) · OPEN (no live teacher run yet: no `ANTHROPIC_API_KEY` in the session).
**DECISION (owner, 2026-12-12):** concern range `0xF6__` is the Rubicon lifecycle (D-DT64-7 §1a table: `0xF6__` was reserved). Hardcoded behaviour, registered by DT64 from a compiled table (D11'', D13'', C1).

- `lance-graph-dt64/src/rubicon.rs`: lens `0xFFFF_F600` (word 0 `advance_on_revision`, arity 3); class `0xFFFF_F601` (fields `phase`, `effect`, `counterfactual`, `next_phase`), method 0 `route_on_revision`, one effect writing `next_phase` through `F600:0`. DT64 executes nothing.
- `crates/lance-graph-flow` (new, standalone `[workspace]`, root `exclude`): the #2077/#2078 cold boundary. Teacher text → `parse_candidate` (once) → `BindStore::method_ref` → `admit` → the contract's `KanbanColumn::advance_on_revision`. The teacher's claim is compared, never obeyed. Rig (AdaWorldAPI fork) behind feature `rig`; `examples/teacher_p2.rs` is the live round.

OPEN: the live round needs `ANTHROPIC_API_KEY` as an environment variable (a Claude key cannot be a network secret), picked up by a new session. P3 (a real method over the #2160 virtual bag) is not started.
