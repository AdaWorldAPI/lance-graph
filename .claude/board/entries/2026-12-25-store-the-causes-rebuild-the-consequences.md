# D-CAUSE-0: 128 causes answer for four billion derivations, and what they cannot answer

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/causal_reconstruction.rs`, 16 tests; `tests/causal_reconstruction_memory.rs`, 1 test) and MEASURED (`examples/causal_cost.rs`). Tests only; `src/` of every crate is unchanged. Synthesis, conditions and reuse map: `docs/research/2026-12-25-causal-holocube-synthesis.md`. Reported on EXO-489.

**Finding.** A chain of 32 causal diamonds is 128 resident rows, 2,064 bytes. Existence, exact count (2^32), moments, cheapest derivation, signed influence and causal origins are folds over those rows. Existence, count and influence also run as registered methods. An intervention is one presence bit under the same method. Small chains agree with a full enumeration.

**Multiplicity is an echo, not noise.** It is exact and computable. What must be stored is the cause, its source, and any occurrence or exception the causes do not explain.

**Evidence is not the count.** Two tables with 2^32 derivations each differ only in the origins every derivation needs. One 64-bit set per slot shows it, in the same fold. `lance-graph-nal` already refuses evidence that shares a root; the two are not connected.

**Limits, each with a test:** a repeated observation is irreducible; shared uncertainty needs a split per shared origin; the number of different path values can be 2^d; walks on a cycle do not settle; two causes with one observation stay undecidable until an intervention.

**Rewrites depend on the question.** Merging `x + x` into `x` is right for existence and wrong for a count. An equality-saturation pass needs the observation, not only the expression.

**Gaps:** no terminal ORs a set per group; no executable word groups, so the registered method spends 385 words and 2,151 allocations on 128 rows; moments along a chain are lab code; several inputs that must hold together, thresholds, and negation in a recursion are untested. Cache misses were not measured.

**Falsifiers.** Eleven deliberate breaks, each red, three of them in the shipped executor.
