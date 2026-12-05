# EXO-327: a cube join side restricted by a stored set, counted as a bag, co-addressed

**Date:** 2026-12-04 · **Status:** MEASURED (PostgreSQL 16.15, local socket) · **Linear:** EXO-327, EXO-140 · **D-id:** D-QSP-VROW (cube in and out)
**Code:** `crates/lance-graph-xlog/src/cube.rs`, `Cube::restrict`. **Tests:** `crates/lance-graph-xlog/tests/cube_restrict.rs` (10). **Gate:** `crates/lance-graph-xlog/examples/cube_pg_bijection.rs`, case 5.

## What changed

`Cube::restrict(side, col, set)` restricts a join side to the rows whose column `col` holds a member of a stored set (`add_set`). Either column may be restricted, the join column included.

**It is co-addressed, following the register contract (#2160 / EXO-332) and ADMISSION B.** No lane value is used as a read address, and there is no `Semijoin` and no `Gather`:
- **Join column:** the side's counts, from its own `GroupReduce Count` program, are masked at their own coordinate `p`.
- **Free column:** `c(p) = [p ∈ S_join] · Σ_f M(p, f) · [f ∈ S_free]`. `M` holds the relation's resident multiplicities at the law address `x · n + y`. It is the bag beside the pair plane: a pair held twice counts 2 in `M` and 1 bit in the plane. It is built once per relation state by one counting pass, where each row's own coordinates are the write address, and dropped with the plane. Every read is addressed by the loop's own `p` and `f`.

Other properties:
- A free-column restriction needs a single-tile cube, because `M` holds `n²` counts. A tiled cube refuses it as `Tiled`.
- Multiplicity is kept. A body's `Restrict` (EXO-457), by contrast, answers distinct witnesses.
- Composing a restriction runs nothing.
- Refusals: `RestrictedTwice`, unknown set, a join as the side, a bind on the join column, and `RestrictedMaterialize` (below).

The first version of #2307 lowered the restriction onto `Filter::Semijoin` (a `Gather` of the set at each row's column value). That read was withdrawn as inadmissible under ADMISSION B ("a position derived from another relational column … is not admissible as a read address"; EXO-140). The owner chose the co-addressed rework.

**`materialize_rows` over a free-column restriction is refused (`CubeRefusal::RestrictedMaterialize`).** DECISION under ADMISSION B (`entries/2026-10-20-six-decisions.md` §1):
- To build those rows, the terminal would have to test each decoded row's free value against the set (`has(m, f[i])`). That uses a value from a relation column as a read address.
- §1 does not admit "a position derived from another relational column or table … as a read address". Its only exception is frozen-codebook decoding as representation translation that "does not become a relational lookup mechanism". A set-membership test is a relational lookup.
- No text exempts a materialization terminal, and EXO-140 leaves these call sites unclassified. So the lookup was removed rather than admitted.
- The terminal and its `keep[j[i]]` read predate this change and are unchanged.
- A join-column restriction still materializes. It is carried by the restricted support (`keep`), so it needs no new read.
- Counts over a refused view (`join_size`, `bag_count`, `column_counts`) are still answered.

## Measured

`User.find(k).permissions` with `roles.active AND permissions.active`, on zammad-rs's capture (37 `roles_users` and 130 `permissions_roles` pairs, with duplicates in both). Join size per user:

| | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|---|
| PostgreSQL 16.15 `count(*)`, filtered | 68 | 28 | 52 | 28 | 52 | 28 |
| `Cube::restrict`, then `join_size` | 68 | 28 | 52 | 28 | 52 | 28 |
| relations as stored (unfiltered) | 84 | 66 | 64 | 66 | 64 | 66 |

`cube_pg_bijection` against PostgreSQL 16.15: 8 cases. 4 pass: outbound × 2, the bag join, and the filtered join. 4 fail, all disables: local as key, swapped coordinate, relation read as a set, restriction dropped. 0 unsupported; before this change the filtered join was UNSUPPORTED.

**Disable runs, each guard removed alone, all red in `cube_restrict.rs`:**
- the free-column set ignored in the fold;
- the join-column mask ignored;
- multiplicity read as presence;
- the `materialize_rows` refusal removed;
- a tiled cube admitted;
- the multiplicity lane not dropped when the relation changes (a restricted read after `add_edge` / `retire_edge` / `refold`).

## Answers to EXO-327's questions

1. **Join-column filter:** yes, mask the product at the group's own coordinate.
2. and 3. **Free-column filter, pairs and occurrences:** a fold over the resident multiplicity lane at the law address. That is the "second lane of multiplicities beside the plane" from question 3.

**OPEN:**
- Deriving a restriction set from a registered predicate/property lane is future query-lowering work; #2307 accepts an already stored set.
- The resident multiplicity lane is currently the single-tile `n²` representation; a tiled representation is separate work.
- Materializing rows over a free-column restriction is refused; building them needs an admitted co-addressed row path, which is separate work.
