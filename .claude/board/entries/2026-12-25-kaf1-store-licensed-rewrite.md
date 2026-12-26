# The codegraph store licenses a generated rewrite (2026-12-25)

**Status:** MEASURED, lab only. `Codegraph::licence` (`certificate_store.rs`),
`examples/licence.rs`, `codegen.py --licence`, KAF-1 REPORT F12.

First consumer of the verdict certificates. `Codegraph::licence` reads every lane-0 certificate on
the store and licenses a rewrite that rests on their invariant only if each entails the required
rung; with no certificate of the store's own revision it refuses, and it refuses code of any
revision but the store's. The KAF-1 generator computes the revision of its input LLBC and asks it;
on LICENSED, emits the canonical-delta comparison (`diff_licensed`: compare the restricted deltas,
not the rows they build), which the XOR law alone does not license.

- LLBC of `82f62b216` (the store's revision `9bd8328e…`), `main` store, `kaf1_main` census, at
  Causes: LICENSED, 6 writers, weakest Causes, rests on a lemma (the pattern-checked producers).
  Both rewrites are emitted.
- the older fixture LLBC (`54d592cc…`): REFUSED, OtherRevision. Before review it was licensed,
  so a sibling arm such as B2 would have been too.
- `main` store + `kaf1_18cdd8c` census: REFUSED, nothing placed. Only the law-licensed rewrite is
  emitted.
- `the_licensed_rewrite_needs_its_licence`: equal to the row comparison on every head pair;
  diverges on an injected non-canonical delta.
- 6 licence tests; the rung-ignoring disable turns 2 of them red.

OPEN:
- the certificates carry no invariant column, so the licence assumes one invariant per store;
- the lane-0 filter is never exercised: attaching already hands back every non-base arm;
- `after`'s allocation-free in-place comparison is not generated.
