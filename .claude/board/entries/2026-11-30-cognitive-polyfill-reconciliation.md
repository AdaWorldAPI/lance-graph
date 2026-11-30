# Cognitive polyfill reconciliation of #2245, and the deterministic Rubicon foundation

**Date:** 2026-11-30 · **Status:** RECONCILED (docs only) · **Plan:** `.claude/plans/2026-11-30-cognitive-polyfill-reconciliation.md` · **Linear:** EXO-510

#2245 checked against source at `4af2ac8bb` (ndarray `2d730df`, lance-context `177968b`): 29 matrix rows and 25 corrections. The main ones:

- #2228/#2229 were reverted by #2231. No resident squash exists.
- act-r selects only (`lib.rs:9`, no learning). It does not refuse duplicate `rule_id`, and it refuses non-finite scores only on eligible candidates.
- There is no receipt (thought-git `lib.rs:34-40`; #2224/#2225). The former receipt's meaning is kept; its storage is not.
- `ThoughtTables::read` copies 512 bytes and allocates through `restrict` (M2).
- kanban `Commit` is DECLARED only.
- No production method has ON, WHEN and DO together. ON/WHEN/DO is a hypothesis (EXO-489).
- The native masked argmax exists (ndarray #425–427, mask-risc #2079). M1 is ACT-R's semantic composition over it, not a kernel.

DECISION (operator): the immediate objective is a deterministic Rubicon foundation, not a learning loop. Learning (M4, STAUNEN fixture, NSL, arms A–F) is deferred. KAF-1 (2026-11-29) is the closest existing run and the starting point of slices 5–6.

OPEN: seven board contradictions (plan §0 and §10), plus a semantic decision on duplicate `rule_id` and non-finite scores (slice 1).
