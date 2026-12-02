# thought-git: positional paged deltas; Lance stable row ids add nothing (2026-12-02)

**Status:** MEASURED, test only, Lance 15.0.0, no compaction. No timings reported.

**Stable row ids.** `crates/lance-graph-thought-git/tests/stable_row_ids_mor_probe.rs` lands the same three cycles through `LanceCycleWriter` into two stores, one created with `enable_stable_row_ids` and one without. Cycle 3 rewrites a row that cycle 1 landed.
- Merge-on-read keyed by NodeGuid equals the resident state at every version, in both stores. NodeGuid is read in place as the 16-byte key facet at the 512-byte stride; keys are minted with `mint_for`, never `NodeGuid::new`. The `row` ordinal is checked against the identity, never used as it.
- On the ON store, `delta()` inserted rows equal the fragment diff, by NodeGuid and non-empty, with 0 updated rows. On the OFF store, `delta()` still refuses.
- Both disables fail as they should: a swapped key facet, and a correct NodeGuid with a wrong ordinal.
- Consistent with EXO-511 ("stable row ids stay off") on Lance 15.

**Paged deltas.** `Table.deltas` was `HashMap<u32, RowDelta>`. It is now `spaces/paged.rs` `PagedDeltas`:
- Addressing: the W0 position's four bytes select shelf → page (one 64k table, 256 × 256) → tile (256 rows) → row.
- Reserve, don't claim: every level is a 256-bit presence plane (reserves 256 positions for 32 bytes) plus only the present children, packed by rank, as `RowDelta` packs slot words. A shelf, page, tile or row slot is claimed only when a write reaches it, and released when it empties. The address space covers 2³² rows (2 TiB of 512-byte rows).
- Iteration is in position order, so `land` no longer sorts.

Saccades, the `write_parallel` scratch maps and the `rebase_onto` dedup are now indexed by W lane, table index or a W0-position bit plane. No hash map remains in the crate. All crate tests pass; clippy and fmt are clean.

OPEN:
- Claim cost is per written row plus 32 bytes of plane per claimed level. A claim below existing children shifts at most 255 entries. Neither cost is measured, and neither is lookup (four rank steps versus one hash).
- NodeGuid → ordinal still goes through hash maps in `contract::alpha` (`AlphaAllocation::ordinal`, `AlphaOverlay.at`).
- The KAF-1 writer census (`2026-12-02-kaf1-diff-equivalence.md`) was taken over the hash map. The writer set now goes through `PagedDeltas`, so the census has to be re-run.
- `cycle_id_compaction_probe` and the D-LNC-5d probes have not been re-run on Lance 15.
