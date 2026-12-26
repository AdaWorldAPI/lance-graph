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
bind a second time. Quack's `bind::Draft` is too narrow to be the seam
(eq/ne, count/rows, one table).

```
text → parse → semantic → LogicalOperator → demand::classify → lower_plan(Binding)
     → quack::Query → quack::lower → mask-risc Program → execute over borrowed lanes
```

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
- two-hop `count` → `Σ_b in(b)·out(b)`: one `GroupReduce Count` per edge
  table keyed by the shared node, then one checked fold over the two count
  lanes. The lanes are multiplicities, not masks, and neither program reads
  the other's output;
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
refusal is the answer. There is no silent fallback to DataFusion inside the
seam; a caller that wants one must make that routing decision explicitly and
visibly.

Current gaps (each is a primitive gap, not a seam bug):
- **three or more hops** — needs a foreign-value sum (the two-hop factorized
  rule is legal for count/sum, illegal for count-distinct across factors);
- **rows after a hop**, and `DISTINCT` / `ORDER BY` / `SKIP` / `LIMIT` over
  rows;
- **a term about two nodes after a hop** (`a.age < b.age`, `a.x > 1 OR
  b.y > 1`) — demand is `Bindings`;
- **an ordered compare on a `u32` property**;
- **variable length** — hop chain over a computed frontier.

### A condition after a hop is read through the edge

Each `AND` term of a `WHERE`, and each property map on a node, must be about
one node. It is evaluated in the pass over the edge table, through the endpoint
column: `RangeI32Via` / `EqU32Via` for the value, a `Semijoin` with the
property's resident validity plane for `null`. No mask over the nodes is built,
so the forbidden `Keep` → `Semijoin` never arises. `NOT` picks the terms that
are FALSE (`reached(.., want: false)`); complementing would keep the unknown
rows.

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
- After a hop, `count(b.p)` semijoins the endpoint with `p`'s plane. The plane
  is resident node state, so this is not the forbidden `Keep` → `Semijoin`.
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
