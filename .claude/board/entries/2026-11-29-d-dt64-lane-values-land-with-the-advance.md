# Lane values land with the DR advance

**Date:** 2026-11-29 · **D-ids:** D-DRISA-M1, D-DRISA-M5, D-DT64-7 O5 · **Status:** done

**DECISION (2026-11-29, G3).** The workbook representation (#1963 §9) uses
dedicated u64 lanes. Classes whose declared representation is u32 or i32 keep
it; lanes are not widened universally. Changed lane tiles persist through the
single writer, at the same admitted version as their presence and any layout
change. An unchanged tile is not written.

**What was built.** `MapLog::advance_lanes(source, relation_map, changes,
binding, tiles)` lands the changed tiles of bound lanes in the advance's own
cycle, next to the map change and the marker. It reuses #1993's cast mechanism:
- a tile's values (64 or 256 u64) take one 512-byte cast per 64 words, and its
  presence takes one more cast;
- each cast is written on behalf of the owning mailbox and sealed by
  `LanceCycleWriter` as one version.

Admission comes from the owner's `LaneBinding`. A field outside
`binding.fields()` is refused, and an admitted field lands at the lane address
`binding.addr(field)` resolved. `MapLog` grants no authority over lane
addresses.

Lane rows carry `LANE_ROW` (bit 62), so a map entry and a value entry never
share a row. `changes_of` skips lane rows. `restore` returns `Restored::lanes`,
each tile as of the last cycle that wrote it.

**M1 and D4 re-read.**
- M1 (#1955) is the layout correspondence. `LaneBinding::check_bound` already
  checks it, so it does not block the workbook landing.
- D4 (DR → Lance through the one writer) was exercised by #1993 for the map. It
  is exercised here for bound lane values.

**Tests.** 2 new, both on the real writer or an in-memory sink.
1. Two advances. The second changes one field. Restore returns the newer tile
   for that field and the older tile for the untouched field. The map still
   replays, and each advance is one Lance version.
2. A field outside the binding, a mis-shaped tile and a repeated tile are each
   refused before a version is claimed.

Two disables turn test 1 red: restore keeping the first cycle's tile, and the
row key dropping the lane.

**OPEN.**
- G2, the tag/payload bit budget of the u64 cell word, is still an open gate.
- Intake has no u64 lane encoding (`OwnedLane` is u32/i32), so the report-rs
  call site cannot hand u64 workbook lanes yet.
