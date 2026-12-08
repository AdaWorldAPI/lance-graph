# EXO-469: positional lanes, no string on the bind or check path; mailbox-lanes retired

**Status:** IN PR (branch `claude/exo469-positional-lanes`). Steps 1–4 of `2026-11-26-mailbox-lanes-retire-and-positional-lanes.md`. Step 5 (xlog-cube, xlog repo) OPEN: no push access from this session.

DECISION: EXO-469 (lance-graph · Decisions). Coordination: EXO-555.

## What changed

- `LaneSource::lane_of(class, rev, field, frame)`: the `&FieldRef` parameter is gone. The signature is the structural witness: no source can be handed a label or an IRI on the bind or check path.
- `LaneBinding` keeps positions, `LaneAddr`s, law lanes and the basis digest. `bind_lanes` and `check` read the view's revision and field count and the store's witnessed digest, nothing else. `LaneRefusal::PredicateChanged` is removed.
- All 32 `LaneSource` impls key by position. The 14 that compared IRIs or labels hold a table fixed when the source is built. A source serving a basis in another order resolves it once at construction (`DirLanes::registered`, `LicenseLanes::registered`, quack-boundary-lab `Source::registered`). That is a membrane step, not a per-call path.
- `lance-graph-mailbox-lanes` is removed. It resolved write targets by IRI on every `act` (`writable(iri)`, the `cascade` IRI compare), so making it positional meant redesigning the write path EXO-469 retires. Its one outside dependent, `virtual-address-lab/tests/mailbox_method.rs` (D-VAS P1: ON/WHEN/DO through `act`/`when`), is removed with it.

## Observed vs not

- OBSERVED: semantic invariance. A view reordered, replaced or renamed after the bind moves no lane. Tests: dt64 `no_later_view_moves_a_bound_lane`, `a_view_reorder_after_the_bind_cannot_redirect_a_bound_lane`, `renaming_after_the_bind_moves_no_lane`; report `a_disagreeing_view_cannot_change_what_a_position_names`, `renamed_labels_and_iris_bind_the_same_lanes`; quack-boundary-lab `a_later_view_is_inert_and_a_changed_mapping_is_refused`; dir-sim, mapping_polyfill and bound_read equivalents.
- OBSERVED: allocations (dt64 `tests/no_string_path.rs`). A three-field bind allocates 1 (the address table) with or without labels. Before, the bind cloned each `FieldRef` into the binding. A check allocates 0, under the bound view or a renamed one.
- OBSERVED: cold refusal kept. `BindStore::resolve` still witnesses the whole basis and refuses a reordered view.
- NOT REPLACED: WHEN/DO on mailbox columns. After this PR no executor composes a guard and an effect over `MailboxSoA` columns. The address half stays witnessed on the lab `Grid` (`virtual-address-lab/tests/cube_method.rs`). D-VAS rows A–F and R7–R14 are marked on `STATUS_BOARD.md`.
- SUPERSEDED: the allocation pin `a_read_only_act_allocates_what_was_measured` (43) went with the crate. `no_string_path.rs` is the pin that remains.

## Disable runs (committed tree, restored after each)

- A: clone every label in `resolve_counted`. Red: `a_bind_allocates_the_same_with_or_without_labels` (2 vs 5) and `a_check_allocates_nothing` (64 vs 0).
- B: witness the basis digest on every bind and check (`check_basis(.., Some(entry.basis))`, the pre-EXO-469 hot-path hash). 12 tests red across dt64, report and quack-boundary-lab: every semantic-invariance witness above.
- Restored: 264 passed, 0 failed for dt64 + report + quack-boundary-lab.

## Cost

`cargo run --release -p lance-graph-dt64 --example lane_check_cost`, this container (4 cores, load about 1.4), main (075602c) and this branch built separately and run interleaved three times. Median ns per `check`:

| bound lanes | main | this branch |
|---|---|---|
| k=1 | 29.0 | 26.9 |
| k=4 | 35.2 | 28.9 |
| k=16 | 69.5 | 39.2 |

A reordered view is not refused any more: it is checked at 26.8 ns, the same as the bound view. On main it was refused at 28.8 ns.

## Open

- xlog-cube (xlog repo): intake by string key and tuple-set output (entry 2026-11-26, step 5).
- report-rs `src/xverweis.rs:399-401`, `workbook_delta/dt64/p21_lane_socket_lab.rs:188`: move to the new `lane_of` once this lands.
- WHEN/DO over mailbox columns has no executor; re-homing it belongs with native-authority / activation work (EXO-555, Kimi), not with a copy of the retired crate.
- dt64 `mask_where` / `unspecified` still look up `schema.get(&f.predicate_iri)`: a later slice.
