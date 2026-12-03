# #2160 law register contract vs a Lance 15 BTree, position → latest row (2026-12-03)

**Status:** MEASURED, test only, debug build (`CARGO_PROFILE_DEV_DEBUG=0`; release builds are not used). One run on a shared 4-core VM. Probe `crates/lance-graph-thought-git/tests/law_vs_btree_probe.rs`.

Setup: one 64k table written once in position order into a stable-row-id store, then 3 cycles of 512 sparse rewrites (1,520 distinct positions). Oracle: one scan with `_rowid` and `_rowaddr`, latest cycle wins.

- **The law holds.** Every W0 row's stable row id equals its position, and each cycle's row ids sit above the previous cycle's. So position → latest stable row id is `contract::lane_law` identity plus the rewritten positions, held by the tile law (`tile × 256 + row`, presence planes). Exact at all 65,536 positions.
- **The BTree answers in row addresses, not stable row ids.** On this store `search(Equals(position))` returns `fragment << 32 | offset`, e.g. position 2 → fragment 1, offset 59, while its stable row id is `0x1003b`. A stable row id needs a second lookup. Against the latest row address it is exact at all 65,536 positions.
- **Per lookup, median over all 64k positions:** LAW 51.1 ns (median of 5); BTREE 86,513 ns (median of 3). Debug build: the ratio, not the absolute numbers, is the reading.
- Disables red: `genesis_order` (W0 written in reverse; the law assertion fails), `exceptions` (rewrites ignored; LAW wrong at 1,520 positions).

The BTree also violates #2160 (a second structure holding sorted keys); this measures the cost on top of that.

OPEN:
- The exceptions here are taken from the oracle scan. In production they come from the writer's own append receipts; not wired.
- Behaviour after compaction is not measured (compaction is deferred to the next PR).
