# One W0 index serves resident thought-git branches; `temporal.rs` stays the oracle (probe)

**Date:** 2026-12-02 · **Status:** MEASURED (lance 14.0.2, debug profile, local tempdir) · **Follows:** `2026-12-02-d-lnc-5d-exo511-probes.md` (PR #2261)
**Probe:** `crates/lance-graph-thought-git/tests/w0_index_branch_probe.rs` (2 tests, gated on `land`). Test-only; the one non-test change is a `lance-index = "14.*"` dev-dependency. Nothing in production changed. Separate fixture from the sealed cycle store (R7 of `exo511-compaction-middle-ground-v1.md` refuses indexed datasets).

## Rule tested

For a predicate that reads only its own row:
`M_branch = (M_W0 \ D) ∪ matches(branch view, D)`, with `D = checkout(head).changed()`.
Built once over W0 and shared by all branches: `M_W0` and four status masks per query, the (temporal key, ordinal) permutation, the per-owner (cast_seq, ordinal) chains, and a reverse dependency CSR. Per branch only the rows in `D` are read through the view.

Compared against `deinterlace_indices`, `classify` and `local_trajectories_indices` over the whole branch view: membership mask, the four status masks, output order (ordinal pointer table) and per-owner chains. Coordinates translated explicitly: oracle positions → ordinals through `pos_to_ord`; Lance row addresses → ordinals through a (fragment, offset) binding read once per dataset version.

## Result

| case | verdict |
|---|---|
| Row enters / leaves through an overlay | PASS. 32 entries, 116 exits over 180 (head × query × deps) answers. The plain union `M_W0 ∪ matches(D)` was wrong in 80 of them. |
| Strict / Aware / Retro, no-receipt row | PASS for refs 3/12/20/35/`u64::MAX` × rungs 0/5/9. All four statuses occur. No receipt is translated in one place: pending = `u64::MAX`, so Strict at a finite head excludes it and the `MAX` horizon admits it. |
| Equal temporal keys | PASS only with the ordinal as the last sort key on both the W0 permutation and the D rows. 484 adjacent ties between an overlay row and a W0 row. |
| Compaction, then rebinding (Lance 14 BTree on `ver` + `knowable`) | PASS. Plan uses `ScalarIndexQuery … ver_idx(BTree), knowable_idx(BTree)` before and after. Prefix compaction `[0,1,2] → [2,3]`; scan order becomes `[80..300, 0..80]` (same placement as D-LNC-5d G5). Lance membership translated through the rebuilt binding equals the resident W0 answer, and the branch rule on top of it equals the oracle, 90/90. |
| Discarded and reused slot | PASS. The old handle is refused; the new generation gets its own `D` (`[120, 121]`). A `D` cache must be keyed by the generation-qualified handle. |
| DependsClosure change on an untouched row | The rule as stated FAILS (24 answers): a row outside `D` changes membership because the row it depends on changed. PASS after widening `D` by the one-hop reverse dependency closure over W0. |

**Order depends on the oracle's input coordinate.** Fed Lance's post-compaction scan order instead of ordinal order, `temporal.rs` returns the same membership but a different order in 15/15 queries (ties keep input order). An index answer matches `temporal.rs` only for a stated input coordinate; this probe fixes it to the W0 ordinal.

**SQL and no receipt.** No receipt stored as `NULL`; `ver <= R` is false for `NULL`, while `temporal.rs` admits a pending row at `R = u64::MAX`. The predicate needs `OR ver IS NULL` at that horizon.

**Disable runs:** 7 guards, each run with `PROBE_DISABLE=<guard>`; each exited 101, printed `DISABLE <guard> APPLIED`, and failed at its own assertion: `plain_union` (membership), `status_patch` (status), `tie_order` (order), `deps_closure` (membership), `handle_generation` (membership, reused slot), `stale_binding` (Lance, after compaction), `receipt_null` (Lance, ref = `u64::MAX`).

**Gates:** `cargo test -p lance-graph-thought-git` all green; `cargo clippy -p lance-graph-thought-git --tests --features land -D warnings` 0; `cargo fmt --check` 0. No timings taken.

## Consequences (proposed, not decided)

1. The rule holds for row-local predicates only. Any `DependsClosure` that reads other rows needs `D` widened by its reverse closure, and that closure needs its own index over W0.
2. An ordered scalar index (Lance `OrderedScalarIndex`, or a Lance 15 `ScalarIndexPlugin`) can supply membership; equal-key order must come from the ordinal, not from the index.
3. Row addresses are a per-version coordinate: every compaction invalidates the binding, and translation must fail closed on an unknown address.

OPEN: whether a Lance 15 `ScalarIndexPlugin` can carry the ordinal tie-break (not run; workspace is on lance 14); widening for multi-hop closures; release-profile cost of the per-branch patch versus the full oracle (not measured); the spec amendment R7 needs before the sealed store may carry an index.
