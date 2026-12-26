# cypher-df-free-planning-step2-v1 — the planner on the real parser, two-hop counts, rows

**Status:** IMPLEMENTED as v3 (2026-12-26), after `/5plus3`. Ledgers in §7 and §8. Step 2 of five; step 1 (#2497)
moved the Cypher front end to `lance-graph-cypher`. Steps 3 (filters on joined
tables, top-k) and 4 (64-bit integers, dates) are later PRs.
**D-ids:** D-CDF-2A planner, D-CDF-2B two-hop count, D-CDF-2C rows, D-CDF-2D later patterns join on the node they share.
**Relation to D-CML** (`cypher-mask-lowering-v2.md`, all rows queued): that plan
targets `&[NodeRow]` with in-row relations; this one the tabular
`lance-graph-cypher-quack`. Its RF-BAG refuses every count after a hop. Over an
edge TABLE that is broader than needed, as D-FPW-2 already records; RF-BAG is not
changed for `NodeRow`. Its `Item::Mask` (an opaque handle) and 2C (words in the caller's
buffer) are the same idea in two carriers.

## 1. Frozen decisions

| # | decision | source |
|---|---|---|
| F1 | DataFusion gets no new work; planning moves off it | CLAUDE.md, 2026-09-05 ruling; user go-ahead 2026-12-26 for steps 1–5 |
| F2 | Lower from the bound `LogicalOperator`, never the AST; classify demand first; refuse, never fall back | `.claude/knowledge/cypher-quack-seam.md` §1–3 |
| F3 | A mask is support. A walk count is never answered with a mask | seam doc §2; `cypher-lowering-warden` |
| F4 | Semantics are WALK, as shipped for one hop and as DataFusion answers: the cycle fixture's 2-hop count is 5, not the trail count 4 | seam doc §2 standing oracles |
| F5 | No rows are built. A row answer is a kept mask plus column addresses, read in place | CLAUDE.md "no millisecond results", "a tuple is a zero-copy fold template" |
| F6 | No mask a program produced feeds another program's `Semijoin` / `Gather` | `Filter::Semijoin` doc, `quack/src/lib.rs` |
| F7 | `lance-graph-cypher-quack` builds no DataFusion, Lance or Arrow | `tests/no_engine.rs` |
| F8 | mask-risc and Quack are not changed | this spec needs no new op |

## 2. Inventory (main `a8331b05d`)

**Planner** (`crates/lance-graph-planner/src/`)
- `strategy/cypher_parse.rs`: sets `QueryFeatures` by `contains` on the
  upper-cased text. `lib.rs:339-355` (`plan_auto`) is a second copy with a simpler
  complexity, `0.2 × matches`. `strategy/gql_parse.rs:86-155` is a third; it scores
  0.4 on plain `MATCH … RETURN` (`:74`), is selected as the second parse strategy
  (`selector.rs:124`), runs after `CypherParse` (`compose.rs:30-37`) and overwrites
  every feature.
- Readers of `estimated_complexity` at selection time: `histogram_cost.rs:20`
  (> 0.5), `stream_pipeline.rs:20` (> 0.6), `jit_compile.rs:26` (> 0.7).
- Other word searches, not touched: `mul/compass.rs:99-103`,
  `thinking/nars_dispatch.rs`, `thinking/semiring_selection.rs`, `api.rs:315-321`,
  and `lance-graph/src/graph/graph_router.rs:232-243`.

**Front end** (`crates/lance-graph-cypher/src/logical_plan.rs`)
- `plan_path` (`:386`) with a base plan ignores the start node's inline map, and
  treats an unnamed start node as the base's last variable
  (`extract_variable_from_plan`). `plan_match_clause_with_base` (`:293`) ignores
  the map of a repeated bare node ("no-op"). Reproduced on the DAG fixture:
  - `MATCH (a:Person) MATCH (a {age: 50})-[:KNOWS]->(b:Person) RETURN count(*)`:
    5, must be 1;
  - `MATCH (a:Person) MATCH (a:Person {age: 50}) RETURN count(*)`: 5, must be 1;
  - `MATCH (a:Person) MATCH (:Person)-[:KNOWS]->(b:Person) RETURN count(*)`:
    5, must be 25.
  DataFusion gives the same wrong answers. Measured there too, and not only for
  unnamed nodes: `(a)-->(b), (c)-->(b)` gives 5 for 7, a later path sharing nothing
  is joined on its *target*, and a path that shares an inner node is attached at
  its start.
- `RETURN n` is planned as `n.<id property>` (plus registered property fields).
- The grammar has no write clause and no `OFFSET` keyword.

**Lowering** (`crates/lance-graph-cypher-quack/`)
- `Compiled { program, on, result, demand }`, `On::{Nodes, Edges}`, `Answer`
  (`Copy`), `execute`. `execute` panics on a result it does not expect.
- `peel` drops `Distinct`, `Sort` and `Limit ≥ 1`; right for one row, wrong for many.
- `Demand` does not refuse a relationship variable used for two hops unless the
  query returns it.
- `EdgeTable`: one label for both endpoints, whose columns are row ordinals of that
  node table (a caller contract, not checked). `execute` treats every node row as live.
- Outside the crate: `lance-graph-benches/benches/cypher_df_vs_quack.rs` (matches
  `On` exhaustively and panics when two hops lower) and the shared
  `tests/common/mod.rs`.
- `GroupReduce Count` refuses an empty `Out::I64` and drops a key ≥ K.
- Same algebra, shipped: `Cube::join_size` (`xlog/src/cube.rs:1483`), D-CUBE-COUNTS-1.

## 3. Resolution

### 2A — planner

1. `lance-graph-planner` depends on `lance-graph-cypher` (nom, serde, serde_json,
   snafu; no cycle, no engine).
2. New `strategy/cypher_features.rs`: `detect(query) -> QueryFeatures`, used by
   `CypherParse::plan` and `plan_auto`; both word searches go.
3. Text that `parse_cypher_query` accepts: pattern, variable length, aggregation,
   and the counts of clauses, nodes and edges come from the AST; `has_mutation` is
   false. Other text (writes, GQL, free text) keeps a word search: these are hints
   for scoring strategies, not an answer, so this is not the seam's forbidden
   fallback. The two word searches differed (`plan_auto` lacked `COLLECT` and
   `MERGE`); both sites now use `CypherParse`'s.
4. Fingerprint scan, resonance, truth values and workflow stay a word search: those
   words are not in the grammar.
5. The complexity formulas stay as they are at each site: `detect` returns
   `CypherParse`'s and `plan_auto` keeps `0.2 × clauses` for selection. Their inputs
   become more accurate, so a selection can change where a word was misread.
6. Text that parses as Cypher has one parser: `GqlParse`, `SparqlParse` and
   `GremlinParse` score 0.0 for it (`'ASK '` in a string scored 0.95). Named
   explicitly, `GqlParse::plan` fills the features with the same `detect`.

### 2B — two-hop count

For `(a:L)-[:R1]->(b:L)-[:R2]->(c:L)`, each arrow directed either way, and one
`RETURN` item `count(*)`, `count(x)` or `count(x.p)` with `x ∈ {a, b, c}`:

    walks = Σ_b in(b) · out(b)
    in(b)  = |{ e ∈ R1 : b-end(e) = b, a-end is a node, x.p present if x = a }|
    out(b) = |{ e ∈ R2 : b-end(e) = b, c-end is a node, x.p present if x ∈ {b, c} }|

1. Two programs, one per edge table. Filter: `LIVE ∧ semijoin(far end, NODES)`, or
   the presence plane of `p` in its place at the far end; at the b-end a semijoin
   only when `x = b` and `p` is nullable. Aggregate: `GroupReduce Count` keyed by the
   b-end column into `Out::I64` of `n` slots. The sink drops a b-end past `n`, so no
   semijoin is spent on it.
2. The dot product is `i128`, checked, in this crate; a total past `i64` is
   `Overflow`.
3. **Why two `n`-slot sinks are allowed.** They are multiplicities, not masks (F3,
   F6), neither program reads the other's output, and both are read once by a fold.
   This is the shipped `Cube::join_size` shape. They are still a cost: `16·n` bytes
   per query, stated in the method's doc. No bound on `n` is pinned, because the
   knee (lane-fold capstone point 8) is unmeasured: OPEN. A merge-count over two
   edge orders would need no sink but a second declared order; not v1.
4. When R1 = R2 with opposed arrows one edge can serve both hops. That is WALK (F4).
5. API: `On::TwoHops { first, second, label }`; `Compiled.second: Option<Program>`;
   `Compiled::execute_two_hops(first, second, nodes)`. All execute methods return
   `RunError { Exec(ExecError), Tables(&'static str), Overflow }`, and the wrong
   method for a plan is `Tables` before anything runs.
6. Zero node rows answer 0 without running a program; the edge tables are then not
   checked. The node table's validity planes always are: exact length, clear tail
   (mask-risc accepts a foreign plane that is too long).
7. **Refused, each by its own check:** an inline map on any node or relationship of
   the pattern; an unbound property; any `Filter` in it; a relationship variable used twice; an undirected
   hop; two labels; zero or several relationship types; `count(DISTINCT …)`; three or
   more hops; variable length.

### 2C — rows

For `MATCH (n:L) [WHERE p] RETURN n.p1 [AS x], …` over one population:

1. `Agg::Rows`, the filter and NULL rules as today, `ResultShape::Rows`.
2. `Compiled.columns: Vec<Column { name, col, kind, validity: Option<usize> }>`,
   sized by the query. `validity` is the position in `NodeTable::nullable`, not a
   second declaration.
3. `execute_rows(on, out: &mut [u64]) -> Result<usize, RunError>` writes the kept
   mask into the caller's buffer and returns how many bits are set. No cell is copied:
   the caller reads `lanes[col][row]`, and the validity bit, at each set bit.
4. `RETURN n` answers the id column, because that is what the front end plans for a
   node with no registered property fields.
5. A returned column that the filter never reads is unknown to the program, so
   `execute_rows` checks its lane, kind and validity plane itself (`Tables`).
6. Refused by the rows path itself, since `peel` would drop them: `DISTINCT`,
   `ORDER BY`, `LIMIT ≥ 1`. `peel` refuses `SKIP` and `LIMIT 0`. Also expressions, rows after a hop, and aggregates
   mixed with properties.

### 2D — a later pattern joins on the node it shares

One rule in `plan_path`, because an `Expand` starts at a node its input binds:

1. A path added to an existing plan starts at its first already-bound node and grows
   from there both ways; the part before that node is planned with its arrows
   turned round.
2. With no bound node it is planned on its own and joined with `JoinType::Cross`.
3. A property map on an already-bound node, in a path or alone, is a `Filter` over
   the plan so far, in key order; its label must agree. The existing lowering then
   answers or refuses it.

`extract_variable_from_plan`, which guessed the start of an unnamed node, is gone.

## 4. Non-goals

- Lowering the planner's own `LogicalOp` arena to Quack: `ArenaIR` builds it from
  features, not from a query; that is its own design.
- A SIMD gather in ndarray: the known cost of the endpoint semijoin.
- Trail semantics; three or more hops; changing `Demand`.

## 5. Gates

The two-hop oracle counts pairs of edges in a nested loop, `O(edges²)`. It must not
use `Σ in·out` (today's `walks2` does; it goes), or the tests would restate the code.
Oracles fold over positions; no test collects rows.

| gate | pass |
|---|---|
| G1 | 2-hop `count(*)`, `count(a)`, `count(b)`, `count(c)` equal the nested-loop oracle on every fixture, and DataFusion where it plans them: DAG 4 (support 3), cycle 5 |
| G2 | the same with missing ages, for `count(a.age)`, `count(b.age)`, `count(c.age)`; each differs from `count(*)` on at least two graphs |
| G3 | all four direction pairs, and two different relationship types |
| G4 | an edge with an a-, b- or c-end past the node table is not counted |
| G5 | a total past `i64` is `Overflow` (unit test of the product) |
| G6 | rows: mask, count, and each cell or `null` read at the set bits equal the oracle; three cases keep under a third of the rows |
| G7 | planner, on the context that later strategies receive through `Auto`: a word of any of the four languages in a string selects no other parser and sets no feature; a property named `dataset` does not set mutation; `SET` still does. `GqlParse` alone reads Cypher the same way |
| G8 | every refusal of 2B.7 and 2C.6 has a query that is refused; the wrong execute method, a missing or mistyped returned column, a wrong-length `out`, a foreign plane of the wrong length or with a dirty tail are errors; no node rows is 0 |
| G9 | `SHARED_NODE_CASES` (nine queries) are right on DataFusion for every fixture; Quack answers four and refuses five |
| G10 | disable runs, §8 |
| G11 | `no_engine.rs` green; clippy `-D warnings`; every `lance-graph` and planner test green; no timing claimed |

## 6. Files

In this PR, board files in the same commit as the code: the planner files and `Cargo.toml`; `strategy/mod.rs` docs (`:50-51`);
`logical_plan.rs`; `cypher-quack` `lib.rs`, its docs, `tests/oracle.rs` (the two-hop
refusal becomes an answer, `RETURN n.age` too) and `tests/common/mod.rs`; the bench
arm and `lance-graph-benches/tests/cypher_vs_datafusion.rs` (the bench keeps
`Σ in·out` as its check: at a million edges a nested loop cannot run); `cypher-quack-seam.md` §2 and "Current gaps"; path filters in
`lance-graph-flow.yml` and `dt64-map-table-lance.yml`; `STATUS_BOARD`,
`INTEGRATION_PLANS`, `LATEST_STATE`; `SUPERSESSION-INDEX` last.

Later: the other word searches, joined filters, top-k over the per-node counts
(which this API keeps internal), `D-DYNBAG-5`, `D-NALP-11`.

## 7. Change ledger v1 → v2

| finding | from | result |
|---|---|---|
| `GqlParse` overwrites the features | premise gate | 2A.6, G7, G10 |
| `OFFSET` never parses, so the gate was impossible | code truth | G7 uses `dataset` |
| two more readers of complexity | code truth | formula left alone (2A.5) |
| `RETURN n` cannot be refused | code truth | answered with the id (2C.4) |
| `peel` also drops `ORDER BY` and `LIMIT` | code truth, cascade | 2C.5, G10 |
| repeated relationship variable, inline maps | other views | 2B.7, G8, G10 |
| planner loses an inline map | other views, reproduced | 2D.1, G9 |
| planner attaches an unnamed node to the last variable | found while reproducing | 2D.2, G9 |
| the oracle was the code's own formula | iron rules | nested loop |
| the b-end semijoin changes nothing | other views | removed |
| K is the node population | iron rules, prior art | 2B.3, bound OPEN |
| `execute` can panic on a new plan | iron rules | 2B.5, G8 |
| D-CML and D-FPW-2 not cited | prior art | header |
| merge-count alternative; per-node counts hidden | other views | accepted for v1, recorded in 2B.3 and §6 |

## 8. Change ledger v2 → v3

The three: no P0. Overclaim auditor FIX P1 ×2, P2 ×4; dilution sentinel FIX P1 ×4;
firewall warden FIX P1 ×1, P2 ×3. Two asks went further once measured.

| finding | from | result |
|---|---|---|
| `SparqlParse` / `GremlinParse` can overwrite the features too | overclaim | 2A.6, G7 |
| the two word searches differ; "no threshold moves" overclaims | overclaim | 2A.3, 2A.5 |
| one disable cannot show both halves of `GqlParse`'s rule red | overclaim | one test per half |
| with a pass-through, `GqlParse` alone would plan `EmptyResult` | dilution | it calls `detect` |
| `(:P)-[:R]->(a)` with `a` bound still became a self-loop | dilution, overclaim | measured on DataFusion: each of nine shapes wrong on some graph; 2D is now one rule |
| dropping `walks2` breaks the DataFusion test | dilution | `walks2` is the nested loop, used by both |
| the 4-versus-3 witness must stay | dilution | asserted in `two_hop_counts_are_walks_not_support` |
| a returned column the filter never reads is unchecked | firewall | 2C.5, G8 |
| a too-long foreign plane is accepted | firewall | 2B.6, G8 |
| zero-node shortcut had no gate; unbound property not listed | overclaim | G8, 2B.7 |
| `peel` does refuse `SKIP` and `LIMIT 0` | overclaim | 2C.6 |

**Disable runs: 30 of 30 red**, each on a named test. Two-hop key column; far-end
semijoin; far and b presence; support instead of walks; second table's arrow; rows
under a wrapper; rows after a hop; repeated relationship; maps on a hop and on the
start; foreign plane length and tail; returned lane, plane and column validity; three
wrong methods; zero nodes; overflow; bound map alone and in a path; cross join;
turned arrow; three parsers' affinities; `GqlParse` alone; the syntax tree itself.

**OPEN**
- The largest `n` for which two `n`-slot count sinks are the right carrier
  (lane-fold capstone point 8).
- `MATCH … WITH b MATCH (b)…` fails to plan on DataFusion ("No field named b"), and
  `WITH b AS x` fails semantic analysis. Both are errors, not wrong answers.
- `compass.rs`, `nars_dispatch.rs`, `semiring_selection.rs`, `api.rs` and
  `graph_router.rs` still search the text for words.
