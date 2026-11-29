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

## Update 2026-11-29: the lift (F9)

`lift.py`, an abstract interpreter over Charon LLBC, derives `read_ordinal = row_bytes(self, ord) ⊕ Δ(head)` from `before` with no hand-written term, checks the shared base by term identity, and emits the candidate; the egglog probe proves it from the group axioms with its own bounded seed search (OR control not proved). `after` yields no candidate; the two-address mutant is silent because its base terms differ, which removes the earlier false positive. Two disables red. Open: code generation from the proof, the determinism premise (assumed), CG-5 row format, W1..63 evaluation. Report: `.claude/probes/2026-11-29-kaf1-discovery/REPORT.md` F9.
