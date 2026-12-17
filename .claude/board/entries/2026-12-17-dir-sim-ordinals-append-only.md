# dir-sim: a created node's ordinal is its arrival slot, append-only (2026-12-17)

**Status:** FIXED in `lance-graph-dir-sim`. Operator ruling DTR-CC-050 on EXO-489 (Option B:
the ordinal is assigned at the history-log append, never reused; identity stays `Guid128`).
Provenance, diffs and plans keep carrying `Guid128` only (operator, same session).

Within a lineage dir-sim already kept base ordinals: a snapshot numbers its nodes by
`Guid128`, every version folded on it keeps those slots, a deleted base node keeps its slot
vacant (`land` keys it and writes −0), and `reobserve` appends each sync read to the log as a
delta through the one ordered writer. The one place an ordinal moved was `view::Created`: the
nodes a lineage created after its root (re-observation arrivals and rule creates alike) took
`n..n + c` in `Guid128` order, so a later arrival that sorts first pushed every earlier one up
a slot, and deleting a created node pulled the later ones down.

`Created` is now append-only, the `Dict` pattern: a slot is the position a create was applied
at, `index` is the derived sorted lookup, a deleted created node keeps its slot vacant (lanes
cleared, out of every live plane), and the same identity created again takes its own slot
back. Restore replays each version's delta in stored order, so the slots come back without a
format change. `groups_where` and `users_matching` gate created rows by the live slots instead
of `ones(created.len())`. `delta_len` counts live created nodes; a vacant slot is reserved,
not a delta.

Not changed: a new root (`observe`) still numbers its snapshot by `Guid128`. A population is at
most 65,536 slots (`PopulationFull`), vacant ones included: that is the design bound, one `u16`
page per population; nothing is planned past 64 Ki users (operator).

Tests (`tests/append_only_ordinals.rs`), each failing on the previous `Created`:
`a_later_arrival_that_sorts_first_moves_no_ordinal` (with restore),
`a_departed_node_keeps_its_slot_vacant_and_gets_it_back`,
`simulated_nodes_are_append_only_and_a_vacant_slot_is_no_live_row` (also fails with only the
`groups_where` gate reverted), `a_vacant_created_user_matches_no_key`.
