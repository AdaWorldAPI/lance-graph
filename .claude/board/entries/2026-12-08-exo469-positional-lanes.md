# EXO-469: positional lanes, no string on the bind or check path; mailbox-lanes kept, positional

**Status:** IN PR (branch `claude/exo469-positional-lanes`). Steps 1, 2 and 4 of `2026-11-26-mailbox-lanes-retire-and-positional-lanes.md`. Step 5 (xlog-cube, xlog repo) OPEN: no push access from this session.

DECISION: EXO-469 (lance-graph · Decisions). Coordination: EXO-555.

## What changed

- `LaneSource::lane_of(class, rev, field, frame)`: the `&FieldRef` parameter is gone. The signature is the structural witness: no source can be handed a label or an IRI on the bind or check path.
- `LaneBinding` keeps positions, `LaneAddr`s, law lanes and the basis digest. `bind_lanes` and `check` read the view's revision and field count and the store's witnessed digest, nothing else. `LaneRefusal::PredicateChanged` is removed.
- All 32 `LaneSource` impls key by position. The 14 that compared IRIs or labels hold a table fixed when the source is built. A source serving a basis in another order resolves it once at construction (`DirLanes::registered`, `LicenseLanes::registered`, quack-boundary-lab `Source::registered`). That is a membrane step, not a per-call path.
- `lance-graph-mailbox-lanes` is KEPT and made positional (step 3, retirement, is split out of this PR; 2026-12-08 instruction on EXO-555). `ColumnMap::register(view, class, rev)` resolves each registered field position to a mailbox column once, through `registered_basis`; `lane_of`, `act`'s writable check and `cascade`'s changed-column test read that table by position. No IRI is compared on a bind, check, act or cascade round. ON/WHEN/DO, guarded write-back over `MailboxSoA` and `virtual-address-lab/tests/mailbox_method.rs` (D-VAS P1) run unchanged.
- Retirement stays an EXO-469 decision, for its own PR. Its remaining reasons are the second owner over the mailbox and the actor-style act/cascade/apply loop; the string lookup reason is discharged here.

## Observed vs not

- OBSERVED: semantic invariance. A view reordered, replaced or renamed after the bind moves no lane. Tests: dt64 `no_later_view_moves_a_bound_lane`, `a_view_reorder_after_the_bind_cannot_redirect_a_bound_lane`, `renaming_after_the_bind_moves_no_lane`; report `a_disagreeing_view_cannot_change_what_a_position_names`, `renamed_labels_and_iris_bind_the_same_lanes`; quack-boundary-lab `a_later_view_is_inert_and_a_changed_mapping_is_refused`; dir-sim, mapping_polyfill and bound_read equivalents.
- OBSERVED: allocations (dt64 `tests/no_string_path.rs`). A three-field bind allocates 1 (the address table) with or without labels. Before, the bind cloned each `FieldRef` into the binding. A check allocates 0, under the bound view or a renamed one.
- OBSERVED: cold refusal kept. `BindStore::resolve` still witnesses the whole basis and refuses a reordered view.
- OBSERVED: mailbox-lanes, every test (`cargo test -p lance-graph-mailbox-lanes -p virtual-address-lab --no-fail-fast`) green; clippy `-D warnings` clean.
- OBSERVED: allocation pin `a_read_only_act_allocates_what_was_measured` re-pinned 43 -> 37 (no `FieldRef` clone per bound field, no per-call IRI resolution).
- Disable C: `lane_of` bypassing `ColumnMap` (column = field position). Red: e0 3 tests, lens 1 test. Restored.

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
- mailbox-lanes retirement: separate PR, which must archive its semantic witnesses and negative controls as reference evidence.
- `Column::from_iri` survives only inside `ColumnMap::register` (registration time).
- dt64 `mask_where` / `unspecified` still look up `schema.get(&f.predicate_iri)`: a later slice.
