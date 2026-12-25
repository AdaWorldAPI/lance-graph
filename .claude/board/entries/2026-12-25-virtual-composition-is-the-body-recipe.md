# D-VCOMP-0: an n-ary composition is the body recipe the cube already has

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`lance-graph-xlog/tests/virtual_composition.rs`, 8 tests; `tests/virtual_composition_scaling.rs`, 1 test; `lance-graph-r2il/tests/integration/binding.rs`, `a_bag_sum_is_a_reading_of_admitted_counts`). Tests only; `src/` of every crate is unchanged. Reported on EXO-489; answers EXO-507 as a question.

**Question:** does an existing contract express a composition whose answer is a law over valid addresses, with presence, multiplicity, provenance and sums as readings of it, and without building the `n^k` space?

**Answer:** yes, inside one tile. It is the recipe of `xlog-p2-virtual-correlated-relations-v1` §2: atoms over stored binary relations, bound to one cube and frame, holding no row. No type, lane or opcode is missing for it.

## Seven words, kept apart

| word | in the recipe | contract |
|---|---|---|
| logical dimensionality | its `k` variables | P2 §2 |
| physical representation | role relations `SUBJ(s, x)`, `OBJ(s, x)`: `identity[s] : value` | register contract §0, line 1 |
| address calculation | one coordinate bound per variable; the space is reserved, never allocated | D-DRDT-TILE-POC-1 §1 |
| presence | a role row exists; an absent role is no row, never coordinate 0 | register contract C3, C4 |
| multiplicity | the bindings of the statement variables | C5; the intake declares a class of occurrences (`classid-on-do-call-shape` §4) |
| provenance | one more atom | below |
| projection | which variables a terminal is asked for | P2 §5 |

The shared statement coordinate carries the correlation. Binary relations that share it keep an n-ary fact whole; independent per-variable masks do not.

## Walk and Complex

Both are n-ary. A walk has two roles, and reversing it is another question. A Complex has one membership relation and is invariant under permutation of its members: its pair plane equals its transpose, and three distinct members give 3! bindings of one Complex. Reading a Complex as six directed edges is a choice of the consumer, not its shape.

## Provenance: three forms, one answer

| form | stored | result |
|---|---|---|
| an axis (`k + 1` columns) | one row per (statement, root); a statement with two roots is stored twice | same roots |
| an addressable relation `EV(s, root)` | one row per link; statements untouched | same roots |
| a composition statement → paper → root | no statement-to-root link at all | same roots |

So provenance need not be a stored axis. Asking for roots multiplies the bindings (4 instead of 3 in the fixture), so a walk count is read from the recipe without the provenance atom. Which form a source uses is its intake's declaration. Where roots live durably stays EXO-138's question.

## Scaling

One tile of 256 positions, eight layers, bytes allocated by one count:

| rows stored | witnesses | bytes |
|---|---|---|
| 28 | 256 | 2,116,480 |
| 1,792 | 4,294,967,296 | 2,116,480 |
| 7,168 | 1,099,511,627,776 | 2,116,480 |

32 parallel tracks with the same supports answer 32, where a product of supports claims 32^8. The bytes do grow with `k` (2,272 at `k = 2`): they are the planner's `4^k` states, not addresses.

## EXO-507: `SUM` needs no new primitive

- Over a composition: `SUM = Σ_b 2^b · count(recipe, v in bits[b])`, one count per weight bit. Checked on the issue's bag (85; the support gives 65), on a walk, and over all 32^8 walks from five counts.
- Over a two-column relation: the dot product of `column_counts` and the weights.
- Through a registered bag method, with `run_bag` as it is: one admitted `PopCount` per distinct value gives 85.
- Below the method, `SelFold::SumI32` already sums a position bag exactly (`mask-risc/src/sel.rs`). `run_bag`'s refusal is one adapter's admission, not a missing operation. Whether to admit it there is a convenience and cost question.

## Gaps, measured or read

1. **One tile.** A body refuses a tiled cube, so statements, entities and roots share 256 positions. The two-relation join does answer across tiles. Pinned by `open_gap_a_body_refuses_a_cube_of_two_tiles`.
2. **The count takes no distinctness pairs**; `body_pair` does. The tests use inclusion-exclusion over counts.
3. **No per-coordinate count of a body**, so a sum costs one count per bit.
4. **A repeated base row counts once in a body.** A homodimer's second member is visible to the bag count only. A composed stoichiometry needs an occurrence coordinate at intake.
5. **Planner memory is `4^k`**: about 2 MB at the limit of eight variables.
6. **Not shown here:** a body recipe called through a registered class and method. The tests name relations by `RelId`. Registered admission exists for two-sided join views (`bag_count_view_prepared`); I found none for bodies in the files read.

`Cube::add_nary_relation` rows cannot be body atoms. This composition does not need them to be.

## Falsifiers

Eight deliberate breaks of the shipped code, each red: restriction ignored, components added instead of multiplied, Boolean count, correlation dropped, stale plane after a withdrawal, distinctness ignored, one allocation per bound position, bag positions made a set. The stale plane was first missed: both withdrawals emptied a whole column, which the column projection hides. The test now withdraws a pair whose ends both remain.

## Corrects

- The INDRA P07 witness models each statement as its own relation and answers with counts. Its counts stand; it does not show the composition.
