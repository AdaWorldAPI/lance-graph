# Cypher → Quack seam — where Cypher meaning stops and execution starts

> **READ BY:** `cypher-lowering-warden`, `query-stage-profiler`,
> `fold-carrier-scientist`, and any session that lowers Cypher (or any graph
> query language) onto Quack / mask-risc / R2IL.
> **MANDATORY BEFORE:** editing `crates/lance-graph-cypher-quack`, adding a
> Cypher fast path, or routing any Cypher query away from DataFusion.
> **Status:** CURRENT-CONTRACT for the experimental crate (TEST-PINNED by
> `tests/oracle.rs`); MEASURED numbers in
> `.claude/research/cypher-engine-autopsy.md`.

## 1. The seam

Lower from the **bound `LogicalOperator`**, never from the raw AST. The
upstream parser + `SemanticAnalyzer` + `LogicalPlanner` already bind names
against `GraphConfig` and substitute `$params`; lowering from the AST would
bind a second time.

```
text → parse → semantic → LogicalOperator → demand::classify → lower_plan(Binding)
     → quack::bind::Draft → Draft::bind → quack::Query → quack::lower
     → mask-risc Program → execute over borrowed lanes
```

The target is Quack's own front door, `bind::Draft`. The Cypher crate is only a
`Binder` for one table (`Scope`: the pattern's variables are read from its rows,
`v.p` is a field). It has no comparison, null logic or fold of its own. A missing
capability is added to `Draft`, not here (2026-12-26: `AND`/`OR`/`NOT` over
`Predicate`s, `count_of`, `count_distinct`, `sum`, `min`, `max`).

The first three stages are `lance-graph-cypher`, which has no engine
dependency. `lance-graph` re-exports them. (Until 2026-12-26 they lived in
`lance-graph`, which cannot build without DataFusion.)

## 2. Demand before lowering (the #1305 law)

`demand::classify` returns `TerminalSet | EarlierSet | TerminalCount |
EarlierCount | Bindings`. It decides **which carrier is sufficient** before
any op is emitted:

- one-hop `count(*)` → edge-table row count (one edge row is one walk);
- one-hop `count(DISTINCT target)` → `CountDistinctOrderedU32` over a
  dst-ordered edge table;
- one-hop `count(v.p)` / `sum` / `min` / `max` of either node → the same fold
  over the edge rows;
- two-hop `count` → one masked sum over one edge table: the selection mask
  picks the edges, `SumI32` adds how many edges each walk goes on by, a lane
  at the edge's own row (`EdgeTable::degrees`). No counter per node;
- a population's rows → `Agg::Rows`: the kept mask plus the address of each
  returned column. No row is built;
- `Bindings` → refuse (needs tuples, not a scalar).

**Standing oracles (never delete):**
- DAG `{1→2,1→3,2→3,3→4,4→5}`: 2-hop `count(*)` = **4** paths, **3** end nodes.
- cycle `{1→2,2→1,2→2}`: 2-hop walks = **5**, trails = 4 (DataFusion and Quack
  are both WALK).
- parallel edges `0→1 ×2, 2→2, 2→1`: one-hop walks = **4**, distinct targets = 2.

A mask is support. Never answer a walk count with a mask.

## 3. Refuse, never fall back

Every unlowered shape returns a typed `Refusal` carrying the construct. A
refusal is the answer. There is no fallback to DataFusion, silent or stated
(DECISION, 2026-12-26, below); a refused shape is a gap to close in Quack.

Current gaps (each is a primitive gap, not a seam bug):
- **three or more hops, and two hops with a condition on both far ends** —
  how many edges go on depends on what is asked further on, so no lane
  prepared once holds it;
- **rows after a hop**, and `DISTINCT` / `ORDER BY` / `SKIP` / `LIMIT` over
  rows;
- **a term about two nodes that no single hop joins** (`a.age < c.age` over
  two hops) — demand is `Bindings`. The two nodes of one hop lie at one edge
  row, so `a.age < b.age` and `a.x > 1 OR b.y > 1` do lower;
- **an ordered compare on a `u32` property**, and a compare of two properties
  that are not both `i32`;
- **variable length** — hop chain over a computed frontier.

### A hop is presence bit × selection vector

**DECISION (operator, 2026-12-26):** Cypher and Gremlin run on Quack / mask-risc, never
on DataFusion; vectors only, never a gather.

What a query asks of an edge's two nodes is read at the edge's own row: the live plane
says which rows join two nodes, `EdgeTable::{src,dst}_properties` are lanes, `nullable`
their presence planes. A condition is a vector compare ANDed with the lane's presence,
as in Quack's SQL layer (`bind::BoundField`, `Filter::sql_where`). No program here
contains `Gather` or `EqU32Via` (`a_hop_reads_the_edge_row_only`). A property the edge
table does not carry is refused, never fetched from the node table.

### One path, one bound node

An `Expand` starts at a node its input binds. The front end
(`LogicalPlanner::plan_path`) therefore starts a later path at its first
already-bound node and grows it both ways; a path with no bound node is
planned on its own and cross-joined; a property map on an already-bound node
is a `Filter`. Until 2026-12-26 it attached every later path at its written
start, and DataFusion answered `MATCH (a)-->(b), (c)-->(b)` with 5 for 7.
Cases: `SHARED_NODE_CASES` in `lance-graph-cypher-quack/tests/common/mod.rs`.

## 4. Layout facts are bind facts

`EdgeTable::dst_ordered` decides whether `count(DISTINCT b)` is lowerable at
all. Sort order, uniqueness and run guarantees are V3 representation: they
belong to the binding and invalidate it when they change. They are never
execution statistics.

### Missing properties are bind facts too

Cypher's `null` is a cleared bit in a column's validity plane, never a lane
value. `NodeTable::nullable` names the columns, `TableLanes::validity` supplies
the planes in the same order.

- `WHERE` goes through `Filter::sql_where`; `IS [NOT] NULL` reads the plane.
- `count(n.p)`, `sum`, `min`, `max` conjoin `p`'s plane.
- After a hop, `count(b.p)` reads the presence plane the edge table carries for
  `p`. It must be nullable exactly where the node table's is.
- A nullable id property is an `InvalidBinding`: rows are addressed by it.

## 5. Inherited DataFusion divergences (pinned, not ours to hide)

- `count(n)` / `count(DISTINCT b)` fail to plan — `<var>__id` is hard-coded.
- `sum()` over no rows is NULL; openCypher says 0. Quack returns 0.
- A DataFusion physical plan cannot be executed twice (RepartitionExec).

## 6. Prepared parameters

Quack copies literals into `Pred` with no value-dependent folding, so a
parameter slot is the op index of a sentinel literal: patch and execute.
Measured exact for 1004 values (patched == fresh lowering). If a lowering ever
folds on a value, the slot must move up into `Query`.
