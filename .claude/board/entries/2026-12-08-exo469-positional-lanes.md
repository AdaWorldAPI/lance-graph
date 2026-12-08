# EXO-469: positional lanes, no string on the bind or check path; source basis witnessed; mailbox-lanes retired

**Status:** IN PR (branch `claude/exo469-positional-lanes`, #2332). Steps 1 to 4 of `2026-11-26-mailbox-lanes-retire-and-positional-lanes.md`. Step 5 (xlog-cube, xlog repo) OPEN: no push access from this session. report-rs companion OPEN (see Open).

DECISION: EXO-469 (lance-graph · Decisions, Done): retire `lance-graph-mailbox-lanes`; DT64 lanes are keyed by field position, never by string. Coordination: EXO-555 (comment 5b80757f). An intermediate head (7588b38, aa6a1bf) kept the crate and made it positional; that followed a review instruction and is superseded by the decision. It is not a reversal of it.

## What changed

- `LaneSource::lane_of(class, rev, field, frame)`: the `&FieldRef` parameter is gone. No source can be handed a label or an IRI on the bind or check path.
- `LaneBinding` keeps positions, `LaneAddr`s, law lanes and the basis digest. `LaneRefusal::PredicateChanged` is removed.
- All `LaneSource` impls key by position. Sources that compared IRIs or labels hold a table fixed when the source is built; a source over another basis ordering resolves it once at construction (`DirLanes::registered`, `LicenseLanes::registered`, quack-boundary-lab `Source::registered`).
- NEW: source basis witness. `LaneSource::basis(class, rev) -> Option<BasisDigest>` is required. The source states which basis its position table was built from (FNV-1a 128 over the ordered predicate IRIs; labels excluded). `bind_lanes` compares it with the registered digest; `check` / `check_bound` compare it with the bound digest. Both are one `u128` compare, no string. Mismatch or `None` → `LaneRefusal::SourceBasis { class }`. `CubeLanes::new` takes the digest as a parameter.
- `lance-graph-mailbox-lanes` and `virtual-address-lab/tests/mailbox_method.rs` are removed (commit fb2e137). The crate held no descriptor, `NodeRowPacket`, cycle-sink or `BatchWriter` surface, so the descriptor transport and the original `MailboxSoA` are untouched.

## Why the basis witness

The cold falsifier on EXO-555: register `[A, B]` for class/rev, build a source against `[B, A]` with the same class/rev. Before this change `bind_lanes` checked revision and field count only, so position 0 silently lent `B`'s lane. A positional key is only safe if the source proves which ordering its positions refer to.

## Observed vs not

- OBSERVED (`dt64/tests/source_basis.rs`, 5 tests): reordered source refused `SourceBasis`; undeclared basis refused; a basis that changes after a lawful bind refused by `check` and `check_bound`; the registered basis binds and lends its own lane (pointer-equal); a display-only label rename after lawful construction is inert (equal digests, same addrs on check and fresh bind).
- OBSERVED disable run (`--features disable-source-basis`, committed tree): the three refusal tests red (3 failed, exit 101), the two silent-twin tests stay green.
- OBSERVED: semantic invariance witnesses from the positional step, unchanged (dt64 `no_later_view_moves_a_bound_lane`, `renaming_after_the_bind_moves_no_lane`; report, quack-boundary-lab, dir-sim, mapping_polyfill, bound_read equivalents).
- OBSERVED: allocation pin (`tests/no_string_path.rs`): a three-field bind allocates 1, a check 0. The digest is computed at source construction, outside the measured window.
- NOT SHOWN: native WHEN/DO on a mailbox owner. The retired `act` / `apply` / `cascade` path was the only executable witness; it has no replacement. Research requirement, not a compatibility obligation.

## Earlier disable runs (positional step)

- A: clone every label in `resolve_counted`. Red: `a_bind_allocates_the_same_with_or_without_labels` and `a_check_allocates_nothing`.
- B: witness the basis digest on every bind and check through the view (pre-EXO-469 hot-path hash). 12 semantic-invariance tests red.

## Cost (positional step, unchanged in shape)

`cargo run --release -p lance-graph-dt64 --example lane_check_cost`, main (075602c) vs branch, interleaved three times. Median ns per `check`: k=1 29.0 → 26.9; k=4 35.2 → 28.9; k=16 69.5 → 39.2. The source basis compare adds one `u128` compare per check; not re-measured on this head.

## Evidence preserved

- Retired source and witnesses: `crates/lance-graph-mailbox-lanes/` at `719c575` (main) and at `7588b38` (positional variant); `crates/virtual-address-lab/tests/mailbox_method.rs` at both. Reference evidence, not executable obligations.

## Open

- report-rs companion: `src/xverweis.rs`, `src/workbook_delta/dt64/p21_lane_socket_lab.rs`, `portfolio.rs` must adopt positional `lane_of` and implement `basis()` once this lands.
- xlog-cube (xlog repo): intake by string key and tuple-set output (entry 2026-11-26, step 5).
- Native WHEN/DO on an owner-backed source: research requirement (see NOT SHOWN).
- dt64 `mask_where` / `unspecified` still look up `schema.get(&f.predicate_iri)`: a later slice.
