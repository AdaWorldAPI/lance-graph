# D-VCOMP-1: a relation that follows from a property need not be stored

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/virtual_constitution.rs`, 12 tests; `tests/virtual_constitution_memory.rs`, 1 test) and MEASURED (`examples/constitution_cost.rs`). Tests only; `src/` of every crate is unchanged. Follows D-VCOMP-0, whose files are untouched as the baseline. Reported on EXO-489.

**Question:** D-VCOMP-0 composes 32^8 walks without building one. Is the substrate virtual before that, or was a join written down first?

**Answer:** a join was written down first. The 7,168 stored pairs follow from 256 group numbers and seven group edges, or from the group numbers and one law. Both forms give the same count, the same members at every station and the same pairs, with no member pair stored.

## Corrects D-VCOMP-0

- Its scaling test ran each question once before counting. The 59,036 bytes of loaded relation and the 16,384-byte pair plane were outside its "2,116,480 bytes".
- `rows_materialized == 0` counts witness rows built by the named row builders. It reads 0 while 7,168 derivable pairs and their plane are resident, so it says nothing about them.
- "32 parallel tracks need stored pairs" is not shown there and is false when the track is a property.

## Three representations

| | A: pairs | B: property + group edges | C: property + law |
|---|---|---|---|
| resident relation | 7,168 pairs | 256 values, 7 edges | 256 values, 1 law |
| group sizes | not used | `GroupReduce Count` under presence | the same |
| step | pair plane row | coarse lanes lent by `CubeLanes` | `LaneBinding::borrow_law_bound` |
| members at a station | body support | `MaskOp::Gather` through the property | the same |

Reused: `BindStore` registration, `borrow_all_present_bound`, `bind_law`, `LawProgram`, `CubeLanes`, mask-RISC folds. Lab code: one multiply-add loop over groups (`Fold::compose`).

## Memory in bytes, 256 members and 8 stations

| phase | A | B | C |
|---|---|---|---|
| resident data, kept | 59,036 | 5,196 (three properties, presence, seven edges) | 3,184 (three properties, presence) |
| peak while loading, input rows included | 124,572 | 5,252 | 3,512 |
| cold preparation, kept | 16,384 (pair plane) | 1,388 (two bindings, fold buffers) | 1,368 (one binding, fold buffers) |
| warm question, allocated | 2,116,480 in 36 allocations | 0 | 0 |
| peak inside a question | 2,115,968 | 0 | 0 |
| actual intermediates | pair plane, planner table | 8 counts per station, one mask bit per member | the same |

B and C allocate nothing on their first question either.

## Time, release, one shared 4-vCPU VM, p50 over two runs (indicative)

| | µs |
|---|---|
| A, load the pairs (cold, reported, not a gate) | 127 to 161 |
| A, a question | above 1,000: fails the workspace's time rule on this fixture, so no figure is claimed |
| A, the same question over 7 pairs | 87 to 93, mostly planning |
| B, a question with its checked borrow | 0.7 to 0.9 |
| C, bind and size the fold (cold) | 0.3 to 0.4 |
| C, a question with its checked borrow | 2.0 to 2.6 (the law's modulo per group and step) |

A repeats the same sub-walk for each of 32 members with identical rows. B and C ask once per group. This compares representations on a relation that has groups; it says nothing against pairs that have none.

## What follows

- **Class and presence.** An unregistered class, an unbound property and a source without a presence plane are refused. An absent member holds 0, which is also group 0: ignoring presence gives 33·31·32^6 instead of 31·32^7.
- **Property write.** Moving one member is one value in B and C. A rewrites 128 pairs. A binding made before the write is refused.
- **Group edge write.** Two edge writes in B are 2,048 pair changes in A.
- **Priority** is a (max, +) reading of the same steps. Changing it moves the best walk and leaves count and members alone. A threshold on priority would be a restriction, which is another question.
- **Correlation.** Tracks are a second property with an identity law: 32 walks, 0 of 224 pairs stored.
- **Multiplicity.** A second occurrence of a group edge doubles B's count. A's body is Boolean per pair and loses it.
- **Provenance.** The group edge's row is the route. The walks through it are what withdrawing it removes. No column is added.
- **Tiles.** 1,024 members in four tiles: 127·128^7, folded whole or per 256-row extent. A's body refuses a tiled cube.
- **Range.** The law's modulus is part of the relation: a ring of eight gives eight times the walks of the line.

## Derivable or observed

A stored relation is derivable from a property when every group pair is full or empty. Remove one pair and one block holds 1,023 of 1,024: the law alone is then wrong. Law plus that one observed row is exact (32^8 − 32^6). Only the exception is information. A relation whose blocks are mostly partial should stay stored; a single exception is tested, several interacting ones are not.

## The planner's 4^k

`Plan` keeps `65,536 × 32` bytes for eight variables, one entry per (unbound, bound) pair. A state reads `bound` only at neighbours of its unbound set, and every such neighbour is always bound. So the unbound set decides the state.

| shape, k = 8 | kept | reached | distinct unbound sets |
|---|---|---|---|
| chain | 65,536 | 768 | 92 |
| ring | 65,536 | 741 | 157 |
| star | 65,536 | 696 | 255 |
| clique | 65,536 | 255 | 255 |

Checked on every graph of up to five variables and these four, on a replay of the recursion in the test, not on the private code itself. `2^k` entries (8 KiB instead of 2 MiB) would hold every plan. Not changed here.

## Gaps

1. **A body atom needs a `RelId`.** It cannot be a law over a property. Membership as a relation works today, at two variables per station: four stations at most, one tile.
2. **Law lanes have no reader outside tests.** `bind_law` / `borrow_law_bound` are shipped and unused by any `src/`.
3. **No fold carries group counts through a step** in 64 bits. The loop here is lab code.
4. **Nothing tells an intake that a relation is derivable.** The full-or-empty check is a test.
5. **Not shown:** the composition called through a registered method. Registration here covers the lanes, not the call.

## Falsifiers

Eleven deliberate breaks, each red: presence ignored, track dropped, group size not multiplied, exception counted per group, write keeps the frame, fold allocates, only the last extent, route doubled, planner loses a bound neighbour, priority reads the minimum, ring law read as a line. "Track dropped" was green at first, because collapsing all tracks also gives 224 rows and 32 walks; the pairs are now written by hand. One break stays green: ignoring the coarse edges' presence plane, because the cube already folds withdrawn rows out of the lanes it lends.
