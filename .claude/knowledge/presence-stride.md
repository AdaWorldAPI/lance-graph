# PRESENCE STRIDE

READ BY: anyone touching presence or validity planes, Quack filters over
nullable or absent columns, mask-risc `under` gates or strided views, and DR
lane advances (`MapLog::advance_lanes`).

```text
"{lo}..{hi}" -f $lane.split().and::mask($lane.presence)
```

A lane is read together with the presence plane that qualifies it. Applying
the plane is one AND in the same pass, adjacent to the data it qualifies. A
selection is never turned into a `u32` position per row:
- a bit plane is `n / 8` bytes whatever the selectivity, and stays beside the
  data;
- a position list (DuckDB `sel_t`, 4 bytes per selected row) grows with the
  selection and leaves L1.

Positions are produced only at the edge, where a consumer asks for rows.

The pattern sits beside FACET STRIDE (`ndarray::simd_stride`,
`'{0}..{15}' -f $128.split()`): FACET STRIDE reads the positions of one value
in place; PRESENCE STRIDE reads a lane in place under its presence.

## Where each part lives

| Part | Where | What it does |
|---|---|---|
| Canonical forms | `ndarray::simd_presence`, re-exported through `ndarray::simd` and re-imported by `lance-graph-mask-risc` | gated strided readers (`eq_u32_strided_to_mask_under`, `ternary_match_strided_to_mask_under`, `ternary_match_strided16_to_mask_under`), `presence_in_record`, `live_tiles` |
| Read entry | `LaneBinding::borrow_all_present` (and `_bound`, `_at`, `_selected_present`) in `lance-graph-dt64/src/lane.rs` | one check, then each lane with the plane the source holds for the same admitted address: same frame, row order and scope |
| Fold | mask-risc `MaskOp::Pred { under: Some(plane) }` | contiguous lanes skip dead 64-row words (`*_to_mask_under`); strided views now do too |
| Lowering | Quack `Filter::Plane` / `Filter::is_not_null` / `Filter::sql_where` (plane beside the lane); `Filter::present_in_record` (flag inside the record, one 16-byte pass) | Quack lowers and never evaluates |
| Write set | `MapLog::advance_lanes` (`lance-graph-dt64-lance`) | every tile whose values or presence CHANGED lands in one advance, values and presence together, including a tile whose last present row was cleared (passed with all-zero presence: restore keeps the last written entry). `live_tiles` over a change plane (old XOR new) computes it; over the presence plane it is only the read-side set of tiles worth visiting |
| Audit trail | a recipe's `Keep` mask plane at the shared index, plus one frame per plane | Silver ↔ Gold traced in both directions (EXO-489 DTR-CC-024/025, witness W-BIJ) |

**Codec9 lanes.** For a Codec9 lane (`u8` magnitude plus a `u64` plane),
the plane is polarity, not presence: `P = 0` with a nonzero magnitude is a
present negative value. Present is `P ∨ M ≠ 0`, so the plane alone is never
the `under` gate or a `Filter::Plane` for such a lane.

Across index spaces, a join is the DR binding's concern (`MapTable` / `LocalMap`,
`BindStore`, `MethodRef`), not a presence plane's.

## Contracts

- **#2160:** read `identity[index].key : identity[index].value` at one ordinal,
  join last, and build only the returned cells.
- **#2332:** positions and lane addresses, never a field name or string. The
  flag inside a record is a byte and bit position.
- **#2345:** borrowed lanes, no copied populations. The gated readers write
  into the caller's mask, `live_tiles` is lazy, and nothing is allocated.

## Measured (scratch witnesses on EXO-489 / EXO-618; indicative, shared 4-vCPU VM)

- **W-STR (DTR-CC-039).** Workload: 64 Ki records of 512 bytes, query
  `field == v AND present AND row range`.
  - Contiguous lane with an adjacent plane: 0.09–0.28 ns per row.
  - Strided read, gated by AND after the read: 10–13 ns per row at 1 %, 50 %
    and 99 % presence alike.
  - Presence inside the record: no extra cost over a separate plane.
  - Before this pattern, the strided readers had no gated twin; they do now.
    Their timing with the gate is the next witness.
- **W-PF (DTR-CC-037).** Workload: three-table zip at one index against a
  packed record, above L3.
  - Scans: the zip is not slower.
  - Random lookups: ×1.7 slower.
  - Software prefetch did not help the zip and helped the packed record ×1.6.
- **W-BIJ (DTR-CC-035).** Real intake table and real recipes: the mask planes
  plus the frame carry the audit trail in both directions, and a stale trail
  is refused.
- **W-LAW (DTR-CC-033).** Regular presence as a register law plus one existing
  compare:
  - a range is `add(-a)` followed by a biased `LtI32`;
  - a power-of-two stride is `mul(2^32/d)` followed by `EqU32`;
  - arbitrary presence stays one bit per row.

## Open

- Timing of the gated strided readers (closes the W-STR gap or not).
- `Pred::Range` still has no `_under` twin; it writes the range and then ANDs.
  On an ordered rail a range is a `u16` span (lane-fold capstone point 4).
- Tile skip (capstone point 3): `live_tiles` names the live tiles; the
  executor's tile loop does not yet skip dead tiles.
- Whether "next to the data" also means interleaving presence into a
  contiguous lane, rather than a parallel plane, is not measured.
- Lance whitelist: traced in the 15.0.0 source, which we use (2026-12-26). The overlay format and its flag are already in 12.0.0, 13.0.0 and 14.0.2, with the same "not yet a released feature" text in all four. Nothing built or measured on the write half.
  - **Read:** `RowAddrMask::{AllowList, BlockList}` with `Scanner::with_row_addr_prefilter`. Released; used here by probes and benches only.
  - **Write:** data overlay files (`lance-table/src/format/overlay.rs`). An overlay carries a coverage bitmap per fragment, shared by all fields or one per field, and only the covered values. A covered value sits at its **rank**, the popcount of the coverage below it. An uncovered cell falls through to the base file; the newest covering overlay wins. This is "reserve, don't claim" on disk.
  - **Not released:** a release build refuses to read or write such a dataset unless `LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES` is set; debug builds always accept it. So a test can pass where production refuses.
  - **Trap:** coverage is the CHANGE plane, not the presence plane. A cell whose presence was just cleared must be covered (with NULL), or the old value shows through. Same rule as `advance_lanes` above.
  - **Ours today:** `BatchWriter` holds no filter; its payload names what changed. `MailboxSoA`'s `WriteCell` applies only the fields that are `Some`. `MapLog::advance_lanes` writes changed tiles, each with its presence words. `LanceCycleWriter` appends one 512-byte image per changed row.
  - Probe: D-XHG-8.
