# EXO-555 — the landing commutes with the relation (codegraph witness)

**Status:** MEASURED (test-pinned) · **Date:** 2026-12-08

**Claim tested:** `glove(L_R(S)) ≡_bag R(glove(S))`, with S = the committed
rev1 codegraph store and R = "replace a crate's rows with its rev2 rows".
L_R is `Codegraph::refresh_crate`. Both sides are compared through the
existing query surface: callers, callees, `sites`, impact.

**Witness:** `crates/lance-graph-codegraph/tests/commuting.rs`.
- Oracle: an independent tuple scan of the same TSV files, in the test only.
- Executor: answers from masks and counts; `rows_materialized == 0` is asserted.
- Cases: both crates refreshed, one crate refreshed, and nothing landed (control).
- Anti-vacuity: R changes answers; after R one call pair appears in two rows,
  so `sites` checks the bag, not the set.
- Disable runs (assertion anchors checked): dropping the Retire ops or the Add
  ops in `prepare_refresh` makes both landing tests go red. Restoring the code
  makes them pass again.

**Scope / OPEN:**
- Fixture-sized: two crates, small graphs.
- Grades that come from unread bodies or dynamic dispatch are not compared.
- It shows that the refreshed glove *answers* commute. It does not show that
  the landing is address-native: the `edges_of` value-multiset diff and the
  second store write (§8b/§10 of the EXO-555 convergence entry) are untouched.
