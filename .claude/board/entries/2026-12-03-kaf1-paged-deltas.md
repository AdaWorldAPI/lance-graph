# KAF-1 writer census holds on main after #2268 (paged deltas) (2026-12-03)

**Status:** MEASURED, lab only. Probe `.claude/probes/2026-12-02-kaf1-diff-equivalence/`, addendum
preregistered in its `PREREGISTRATION.md`; follows `2026-12-02-kaf1-diff-equivalence.md`.

#2268 moved `Table.deltas` from `HashMap` to `PagedDeltas` (a rank-packed tree over a generic
`Level<T>`) and added `write_parallel`. The census now follows writes into the container and checks
its code as a summary: `Level<T>` never names `RowDelta`, only `insert` writes a whole `RowDelta`
(from its parameter), and placeholders carry no words. Pattern-checked, not proved.

- B0 (`main` `0126938d3`): PROVED, 6 writers SAFE incl. `write_parallel`; oracle: no divergence.
- B2, B4 (M2, M4 on paged deltas): UNKNOWN; oracle diverges.
- B5 (`remove` leaves an all-zero tombstone): UNKNOWN at `paged.rs:166`; oracle diverges at
  iteration 6. Disabling the container summary turns it PROVED: the summary is load-bearing.
- Falsifier F6 fired on first contact: B0 read UNKNOWN until the census read three LLBC shapes it
  had not met (`trait_` clause key, a parameter moved through a temporary, a derived `Default`).
  Every arm was re-run on the corrected census.

Extraction: Charon exceeded the 14.3 GB memory limit on this crate until `--hide-marker-traits`;
the hidden type of `PagedDeltas::values` alone was 464 MB with marker-trait clauses at every
nesting level. With the flag the whole crate is 60 MB, extracts in about 6 s warm, and A0's census
output is identical with and without it.

OPEN:
- the container summary and the producers are pattern-checked, not proved;
- `cfg(test)` writers remain a declared gap.
