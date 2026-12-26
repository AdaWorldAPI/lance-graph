# cypher-df-free-planning-step3-v1 — conditions on joined tables, then top-k

**Status:** D-CDF-3A IMPLEMENTED (2026-12-26); D-CDF-3B not started. Follows
`cypher-df-free-planning-step2-v1.md` (#2509).

## D-CDF-3A — a condition on a node of a hop

**DECISION (operator, 2026-12-26).** Cypher and Gremlin run on Quack / mask-risc,
never on DataFusion. A hop is not a node table: it is presence bit × selection
vector. Vector compares only, never a gather; all of it algebra and masks in the Quack SQL
polyfill / mask-risc, never shaped as single-item queries. SCOPE: both languages' execution.

**The form.** Quack's SQL layer already has it: a field is a lane and its presence
plane (`bind::BoundField`), a condition is a vector compare ANDed with that plane
(`Filter::sql_where`), and the selection is the resulting mask, never a position list.
A hop uses the same three things over the edge table's rows:

| what a query asks of an edge's two nodes | where it lies |
|---|---|
| do both ends name a node | `TableLanes::live`, one bit per edge; must be stated |
| a property of the source or target | `EdgeTable::{src,dst}_properties`, a lane at the edge's row |
| does it have a value | `EdgeTable::nullable`, that lane's presence plane |
| its id | the endpoint column itself |
| how many edges go on from it | `EdgeTable::degrees`, an `i32` lane at the edge's row |

No op was added. The endpoint `Semijoin`s of step 2 (#2509) are gone too, and an edge
program takes one table. **A two-hop count is one masked sum** (`Agg::SumI32` of the degree
lane under the selection mask). It replaces step 2's two `GroupReduce` counts and their
product loop, which wrote one counter per edge (9,133 µs at 1M). A test reads every lowered program: no `Gather`, no `EqU32Via`, and the terminal is `Count` or
`MaskedSumI32`.

**Quack's front door.** The lowering writes a `bind::Draft` and is itself only a
`Binder` for one table; its own filter language, null handling and aggregates are gone.
What `Draft` lacked was added there: `Predicate::{and, or, negate}`, `count_of`,
`count_distinct`, `sum`, `min`, `max`. The 956 test queries (860 programs, 96 refusals) compile to
exactly what they compiled to before, so the timings below stand. It also answers
more: a term about both nodes of a hop (`a.age < b.age`, `a.age > 1 OR b.age > 1`),
`sum` / `min` / `max` after one hop, and boolean properties.

**Rejected first version (this PR, `7eb91fbed`).** `Pred::RangeI32Via` read the node
lane at the position the edge column holds. Correct answers, but a gather: ADMISSION B
(`entries/2026-10-20-six-decisions.md` §1) does not admit it, and it took milliseconds
at 1M edges. `ndarray::simd::range_i32_via_to_mask` (ndarray #474) has no caller now.

**Refused:** a property the edge table does not carry (never fetched from the node
table), an edge table that carries it with another kind or nullability, a term about two
nodes no single hop joins or about none, two hops with a condition on both `a` and `c`, a condition on a relationship, an ordered compare on a `Code` lane, a compare of two properties not both `i32`.

**Gates.** 189 queries (21 conditions; each node of one hop and two, neighbours, and all at once, of
which those on both far ends are refused) on
four graphs, with and without edges that end nowhere, against a row-at-a-time oracle.
Seven conditions (six of them about both nodes of a hop) times seven aggregates, over one hop
and two. Every guard removed alone turns a test red.

**Measured** (scratch probe, AVX-512, medians of 101, random edges, answers asserted):

| | 10k edges | 1M edges |
|---|---|---|
| one hop, no condition | 0.18 µs | 3.04 µs |
| `a.age > 50` | 1.07 µs | 147 µs |
| `a.age > 50 AND b.age < 40` | 2.22 µs | 292 µs |
| two hops, no condition | 1.53 µs | 141 µs |
| two hops, `a.age > 50 AND b.age < 40` | 3.13 µs | 555 µs |

**OPEN**

- Two hops with conditions on both far ends, and three or more hops: the degree of a node
  depends on what is asked further on, so no lane prepared once holds it.
- Who keeps an edge table's lanes and planes in step with the node table. ADMISSION B
  admits a sequential, version-witnessed projection; no owner builds one yet.
- A condition on one end only is a range over an ordered index (`Cmp::Range`; 2.2 µs at 1M in
  `dr256-ternlog-lab`), which needs an ordering witness for a scalar lane.

## D-CDF-3B — top-k (next)

`MATCH (n:L) [WHERE p] RETURN … ORDER BY n.x [DESC] LIMIT k`. Open before a design:

- The answer has an ORDER, which a mask does not carry. A caller-owned list of `k`
  positions does, and is bounded by the query, not by the rows.
- Where `null` sorts, and which rows win a tie, against DataFusion's answer.
- Whether one bounded pass is a new ndarray primitive or a threshold found with the
  existing folds.
