# 2026-12-25 — D-SQUASH-LANES-0: what a squash between thought lanes keeps today, and what it loses

**Status:** TEST-PINNED (`lance-graph-thought-git/tests/squash_between_lanes.rs`, 13 tests). Tests only; `src/` is unchanged. EXP-028-028 on EXO-489, falsifiers from CR-027 and CR-031 (EXO-656, EXO-654).

The resident spaces have no squash operator. They have the replay `rebase_onto`; the squash gate runs over the oracle's chains.

| question | today | reading |
|---|---|---|
| the same change in several lanes | the replay says `Redundant`, the gate stores it once | right. Composing the stored XOR deltas instead cancels them for every even number of lanes |
| three lanes, three slots of one row | all six orders of replay agree | right |
| a lane's stored row is handed over instead of replaying its rule | the other lane's slot is back at W0 | OPEN GAP: the unit is the 512-byte row, and nothing reports the loss |
| one slot, two values | the value replayed last, reported as `Kept` | OPEN GAP. The gate refuses this over the oracle's chains |
| disjoint writes, but each lane reads what the other writes | the gate accepts and stores a state neither order gives | OPEN GAP: the gate sees writes, never reads; `order` and `seal` list lanes by id |
| support per scope (1a, 1b, 1c, control), and over two scopes as one (CR-032) | distinct roots, once the lanes outside the scope are ablated; two roots that cover it piecewise support each part and not the whole | right, but the caller has to know the scope |
| the same question without a scope | adds two roots whose scopes share nothing | OPEN GAP |
| copies of one root in `resolve::decide` | win when keyed by lane, rest when keyed by root | the resolver is enough; a squash has to pass roots as the key |
| one of two independent roots is withdrawn | the claim stays | right |
| a lane is discarded after the squash | its change stays in the result; blame names the result only | OPEN GAP: take it out by replaying without it |
| landing | the lanes and what they would land are unchanged | right; a squash lands nothing |
| W0 moved | replayed over the new W0, or refused | right. The stored XOR over the new W0 reads as neither value |
| a look that changed nothing | missing from the squash's alpha overlay | OPEN GAP |

The `open_gap_*` tests turn red when a gap is closed. Sixteen deliberate changes to the shipped code, three of them closing a gap: each turned at least one test red, and every test was red at least once.

## OPEN

- Whether a squash refuses lanes that read each other, or records the order. Reads are not recorded per slot today; a look is recorded per row, and only when the caller asks for it.
- Where a delta gets its roots and its scope. It names neither.
