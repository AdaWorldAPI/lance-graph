# D-CAUSE-1: causes as CausalEdge64, and topology bits that need not be stored to be known

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/causal_edges.rs`, 9 tests), timing MEASURED (`examples/causal_cost.rs`). Tests only: no CE64 field, meaning or writer was added, and `src/` of every crate is unchanged. Section 9 of `docs/research/2026-12-25-causal-holocube-synthesis.md`. Reported on EXO-489.

**Finding.** With the cause as a resident edge and its source beside it, 128 edges still answer existence, count and origins of 2^32 derivations. A leaf takes one ternary match over the edge's own bits per admitted thought lane and certification.

**Topology is a consequence of the present edges.** Over 400 presence changes the fold equals a fresh `pearl::hydrate` on all 32 conclusions. It names exactly the edges that went stale, the gap D-PEARL-LIFECYCLE-0 already pins, and says what their two bits should be.

**Evidence.** The set of sources every derivation needs agrees with `DerivationLedger` for every single withdrawal. For pairs only the fold does.

**Premises.** A counterfactual is a choice of thought lanes (W) in the match, without a copy. `hydrate` does not read W, so its caller must keep thoughts out of the sealed chain.

**Limits.** Subject and object are palette codes: vertices that share a code inflate the count. A registered method has no word that matches part of a `U64` (by reading). Without a group key from edge bits every match scans the table: for 128 edges about 19 µs with one match per edge (`Causes` alone), 86 µs with six (any state).

**Falsifiers.** Twelve deliberate breaks, each red, four of them in the shipped `hydrate`.
