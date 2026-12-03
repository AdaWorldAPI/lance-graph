# thought-git: positional paged deltas; Lance stable row ids add nothing (2026-12-02)

**Status:** MEASURED, test only, Lance 15.0.0, no compaction. No timings reported.

**Stable row ids.** `crates/lance-graph-thought-git/tests/stable_row_ids_mor_probe.rs` lands the same three cycles through `LanceCycleWriter` into two stores, one created with `enable_stable_row_ids` and one without. Cycle 3 rewrites a row that cycle 1 landed.
- Merge-on-read keyed by NodeGuid equals the resident state at every version, in both stores. NodeGuid is read in place as the 16-byte key facet at the 512-byte stride; keys are minted with `mint_for`, never `NodeGuid::new`. The `row` ordinal is checked against the identity, never used as it.
- On the ON store, `delta()` inserted rows equal the fragment diff, by NodeGuid and non-empty, with 0 updated rows. On the OFF store, `delta()` still refuses.
- Both disables fail as they should: a swapped key facet, and a correct NodeGuid with a wrong ordinal.
- Consistent with EXO-511 ("stable row ids stay off") on Lance 15.

**Paged deltas.** `Table.deltas` was `HashMap<u32, RowDelta>`. It is now `spaces/paged.rs` `PagedDeltas`:
- A table is one 64k identity space (`TABLE_ROWS = 1 << 16`, 256 tiles of 256, DR's `DR256_GLOBAL_X64`). The address is a law, not a trie: position `tile × 256 + row`, so the tile is the high byte and the row the low byte. A V3 NodeGuid states the same bound, since its `identity` is 16 bits per family.
- Reserve, don't claim: each of the two levels is a 256-bit presence plane (reserves 256 positions for 32 bytes) plus only the present children, packed by rank, as `RowDelta` packs slot words. A tile or row is claimed only when a write reaches it, and released when it empties.
- A W0 position at or past `TABLE_ROWS` is refused (`Refusal::Unallocated`); `write_parallel` skips it. `a_table_is_one_64k_space` pins both sides; removing the bound turns it red.
- Iteration is in position order, so `land` no longer sorts.
- Corrected 2026-12-03: the first version added shelf and page levels to cover the whole `u32` space, which made it a trie. Removed.

Saccades, the `write_parallel` scratch maps and the `rebase_onto` dedup are now indexed by W lane, table index or a W0-position bit plane. No hash map remains in the crate. All crate tests pass; clippy and fmt are clean.

Cost basis (corrected 2026-12-03): the hash map was never the measured design. `2026-10-14-delta-granularity-economics.md` measured 16-byte slot deltas as the default (12 + 16k bytes per dirty row), and `2026-10-14-identity-sessions-morton.md` measured that a 64k class tile (256 × 256) is addressed by position with no trie (558 ns point read against 776–6,725 ns for the trie arms). `PagedDeltas` restores that addressing: a page is that tile. It was not re-timed; nothing in it is new cost.

OPEN:
- ~~NodeGuid → ordinal still goes through hash maps in `contract::alpha`.~~ Done 2026-12-03: `AlphaAllocation` resolves an address by binary search over the key facet, directly over the base when it is key-sorted, else over one sorted `u32` position table; `AlphaOverlay` keeps its claimed rows' `(ordinal, index)` pairs sorted by ordinal. No hash map remains in `alpha.rs` outside its tests. Test `ordinals_resolve_by_search_on_sorted_and_unsorted_bases` covers both paths; forcing the sorted path on a shuffled base turns it red.
- The KAF-1 writer census (`2026-12-02-kaf1-diff-equivalence.md`) was taken over the hash map. `census.py` matches std map methods by short name, so `PagedDeltas::{insert,retain,remove}` needs a rule; Charon is not installed in this container.
- Compaction is postponed (2026-12-03). Row order is fixed by the 64k NodeGuid positions; reordering exists only in the temporary index used for DR64 global-to-local lookup. The `cycle_id_compaction_probe` G5 suffix arm was fixed in #2268 (serial rewrite tasks). Whether Lance's scan order may change under a prefix compaction (EXO-512) stays undecided.
