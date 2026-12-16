# 2026-12-13 — XLOG W2 seam B: a recursive SCC continues on presence planes

**Status:** MERGED in lance-graph #2367 (corrected 2026-12-15); xlog #21 merged at `f42c852`. The measurements and scope limits below remain bounded to the recorded branches.

## What changed

- lance-graph-xlog: `PresenceAtom` lets a frame-checked `PairAnswer` stand in a body atom
  (`Cube::body_pair_over`, `materialize_witnesses_over`). A plane from another frame issue or
  extent is refused with `ForeignAnswer`. `PairAnswer::{andnot_assign, is_empty}`.
  `CubeStats::{nary_relations_added, operands_prepared, operand_words}`.
- xlog-cube: a recursive SCC with one binary member (plus wide members, no put rows) keeps that
  member's delta and full relation as planes. No round decodes a row or adds a relation;
  members' rows are built once, after the fixpoint. `Report::continued` names it.

## Measured (LINEAR_REC_TRIANGLE chains of n steps)

| n | path | rounds | relations added (binary / n-ary) | operands prepared |
|---|---|---|---|---|
| 2 | presence | 3 | 2 / 1 | 4 |
| 2 | rows | 5 | 13 / 13 | 0 |
| 12 | presence | 13 | 2 / 1 | 14 |
| 12 | rows | 25 | 53 / 53 | 0 |
| 48 | presence | 49 | 2 / 1 | 50 |
| 48 | rows | 97 | 197 / 197 | 0 |

`rows_materialized` on the presence path is n + 1: one seed read plus the egress witnesses.

## Census

Re-run with xlog at the continuation branch and lance-graph at this branch: 243 rules,
171 agree with the oracle, 72 refused, 0 disagree; Datafrog agrees on 171. The rows are
identical to `census-2bcb918.tsv` apart from the file label.

## Falsifiers

- lance-graph `tests/presence_operand.rs`. Each of three disables fails its test: no transpose,
  no frame check, no andnot.
- xlog `tests/continuation.rs`, checked against a naive oracle and the row-loop A/B. Two
  negative controls each fail all four tests: the continuation dropped after one round, and
  the full plane not carried.

## Coordinate domain (review fix)

Frame issue and extent did not name a plane's coordinate domain: one frame can hold several tiles of equal size. `PairAnswer` now records its tile and every consumer checks frame, tile and extent (`89bc4e5`). The two-tile falsifier fails with the tile comparison removed. The gap predated this PR in `or_assign`.

Integration-order deviation, not an architectural failure: xlog #21 merged (`f42c852`) before this PR, so xlog `main` pins lance-graph `25d7f3f` until a repin lands. The branch must stay available until then.

## Open

- Seam A (borrowed intake from a source `LaneSource`): the cube still copies host pairs. Do not
  call the path zero-copy end to end.
- The synchronized-reachability rule `t(X,Y,Z) :- t(X,W,V), e(W,Y), e(V,Z)` (wide recursive
  state) stays a future witness. This path admits only a binary recursive state.
