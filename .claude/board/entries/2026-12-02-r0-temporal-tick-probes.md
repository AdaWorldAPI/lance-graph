# R0 temporal probes 1 and 2: witnessed u64 tick bounds and exact durations (2026-12-02)

**Status:** MEASURED, test only. `crates/lance-graph-mask-risc/tests/temporal_tick_probe.rs`, 12/12 pass, clippy clean. No timings reported.

- **P1:** a borrowed u64 tick lane (Microsoft 100 ns UTC ticks) gets a test-side witness (lane, version, rows, digest). `gallop_partition_point` seeks it, and the bounds lower to `Pred::Range` and `execute_extent`. An unsorted lane gets no witness. A stale witness (version, rows or digest) and a witness for a different lane are both refused before any seek. Owners that share ticks are split inside the range.
- **P2:** an exact u64 sum is two `MaskedStridedGroupSum` calls (offsets +0 and +4, stride 8), combined in i128. It stays exact where a plain i64 sum overflows. Duration = Σexit − Σentry over shifted state views, plus edge corrections. Covered: the R0 outage (DOWN 15 min, UP 45 min), an open end, equal ticks, and owner extents.

OPEN:
- mask-risc has no ordered u64 compare (only `MatchU64`). The witness needs a sorted lane, but event time stored in `lg.seq` (arrival) order is not sorted.
- Intake has no 64-bit lane (`OwnedLane` is u32/i32), so this tick lane cannot be produced by intake today.
- A single-u64 witness cannot attest (owner, tick) order.
- Witness validation costs O(n) per digest. Its cost is unmeasured.
