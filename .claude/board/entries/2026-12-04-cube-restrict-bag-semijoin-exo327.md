# EXO-327 — a cube join side restricted by a stored set, counted as a bag

**Date:** 2026-12-04 · **Status:** MEASURED (PostgreSQL 16.15, local socket) · **Linear:** EXO-327 · **D-id:** D-QSP-VROW (cube in and out)
**Code:** `crates/lance-graph-xlog/src/cube.rs` `Cube::restrict`; `lib.rs` `run_lanes_foreign`. **Tests:** `crates/lance-graph-xlog/tests/cube_restrict.rs` (8). **Gate:** `crates/lance-graph-xlog/examples/cube_pg_bijection.rs` case 5.

## What changed

`Cube::restrict(side, col, set)` restricts a join side to the rows whose column `col` holds a member of a stored set (`add_set`). Either column may be restricted, including the join column. It lowers onto Quack's existing `Filter::Semijoin`: the set is a resident plane over the cube's own coordinates, read by one `Gather` per row inside the side's own count program. Nothing new was added to mask-risc or Quack.

- **Multiplicity is kept.** A pair held twice is counted twice by `bag_count`, `join_size` and `column_counts`. This differs from a body's `Restrict` (EXO-457), which answers distinct witnesses.
- **Only a stored set may restrict,** never a `SetExpr`, because a semijoin's plane must be resident state (Quack's precondition on `Filter::Semijoin`).
- **No copying:** composing a restriction runs nothing, and the relations enter the cube once, unfiltered.
- **Refusals:** a second restriction on the same column (`RestrictedTwice`), an unknown set, a join as the side, and a bind on the join column under a restriction.

## Measured

`User.find(k).permissions` with `roles.active AND permissions.active`. The fixture is zammad-rs's capture: 37 `roles_users` pairs and 130 `permissions_roles` pairs, with duplicates in both. Join size per user k = 1..6:

| | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|---|
| PostgreSQL 16.15 `count(*)`, filtered | 68 | 28 | 52 | 28 | 52 | 28 |
| `Cube::restrict`, then `join_size` | 68 | 28 | 52 | 28 | 52 | 28 |
| the relations as stored (unfiltered) | 84 | 66 | 64 | 66 | 64 | 66 |

`cube_pg_bijection` against PostgreSQL 16.15: 8 cases, 4 pass (outbound × 2, bag join, filtered join), 4 fail, all of them disables (local as key, swapped coordinate, relation read as a set, restriction dropped). 0 unsupported. The previous run recorded the filtered join as UNSUPPORTED.

**Disable runs, each guard removed alone, all red in `cube_restrict.rs`:**
- the semijoin leaf dropped from the side's filter (4 tests);
- `materialize_rows` ignoring the restriction;
- the restriction landing on the wrong column;
- a second restriction admitted.

## Answers to EXO-327's questions

1. **Join-column filter:** yes. A side may be restricted on its join column, which masks the product at the coordinates outside the set. Restricting the left side or the right side gives the same count (tested).
2. **Other-column filter on pairs,** and 3. **on occurrences:** both are the same semijoin on the free column, evaluated before the side's `GroupReduce Count`. It filters rows, not plane bits, so duplicates count. No multiplicity lane and no per-member grouped count is needed.

OPEN: a filter on a property value (`active`) still needs the caller to store the class's active ids as a set. Deriving that set from the property's own lane inside the terminal is not done. `IN (…)` on the free column is covered, as a stored set.
