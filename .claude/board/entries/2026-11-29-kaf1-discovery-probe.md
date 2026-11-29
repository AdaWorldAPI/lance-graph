# KAF-1 discovery probe: finding and verifying base cancellation with the existing machinery

**Date:** 2026-11-29 · **Status:** MEASURED, lab only · **Report:** `.claude/probes/2026-11-29-kaf1-discovery/REPORT.md`

The question is whether the existing tools can find and verify the KAF-1 rewrite without being
told it.

| step | tool | result |
|---|---|---|
| expose behaviour | Charon 0.1.297 | yes: calls, `BitXor` loops, the nonzero guard in `between` |
| expose behaviour | Ruff | no Rust frontend |
| find sites | crepe rules + plain fixpoint | `diff` and an unlisted second site, `differs`; `diff` drops out once optimized |
| derive the law | egglog, from group axioms | proved with the seed `B ⊕ ·`; OR control unproved |
| verify | Verus model | law plus canonicality, 8/0; the disable fails |
| verify | execution oracle | equivalence, plus a new test showing canonicality is necessary |

The two arms (crepe and the plain fixpoint) agree on all three LLBC inputs.

Limits:

- The call-level rules flag a mutant whose two reads have different bases, so they produce candidates
  only.
- A call graph built from call statements alone missed `diff`. The closure edge had to be recovered
  from Charon's names.

OPEN:

- lifting `apply`'s loop to `B ⊕ D` (still hand-written);
- def-use rows for the shared-base premise;
- a census of every site that stores a delta;
- evaluating candidates as W1..63 thoughts, which needs a participant hook and `ProposedMethod`;
- the `differs` rewrite, a candidate only.
