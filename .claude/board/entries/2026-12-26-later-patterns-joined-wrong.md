# D-CDF-2D: a later MATCH pattern was joined on the wrong node

**Date:** 2026-12-26 · **Status:** TEST-PINNED, fixed. `LogicalPlanner::plan_path` in `lance-graph-cypher`. Both engines read this plan, so both gave the wrong answers.

**Before.** A path added to an existing plan was attached at its written start node, whether or not the plan bound that node; an unnamed start became whatever variable the plan ended with; a property map on a repeated node was dropped. Measured with DataFusion on the five-person DAG:

| query | answered | right |
|---|---|---|
| `(a)-[:KNOWS]->(b), (c)-[:KNOWS]->(b)` | 5 | 7 |
| `MATCH (a) MATCH (c)-[:KNOWS]->(b)` | 5 | 25 |
| `MATCH (a) MATCH (:Person)-[:KNOWS]->(b)` | 5 | 25 |
| `MATCH (a) MATCH (:Person)-[:KNOWS]->(a)` | 0 | 5 |
| `MATCH (b) MATCH (a)-[:KNOWS]->(b)-[:KNOWS]->(c)` | 5 | 4 |
| `MATCH (a) MATCH (a {age: 50})` | 5 | 1 |
| `MATCH (a) MATCH (a {age: 50})-[:KNOWS]->(b)` | 5 | 1 |
| `MATCH (b) MATCH (a)-[:KNOWS]->(b {age: 50})` | 5 | 2 |

`MATCH (a) MATCH (c)-[:KNOWS]->(a)` was right on the DAG by coincidence and wrong on the graph with parallel edges (3 for 4).

**Now.** An `Expand` starts at a node its input binds, so a later path starts at its first bound node and grows both ways; with none it is cross-joined; a map on a bound node is a `Filter`. `UNWIND` followed by a path (2 for 10) and a variable-length path that ends on a bound node (an error) are right too.

**Evidence.** `SHARED_NODE_CASES`: nine queries on four graphs against a nested-loop oracle, DataFusion right on all, Quack right on four and refusing five. Structure pinned in `a_later_path_starts_at_a_node_already_bound`. Four disable runs red.

**OPEN**

- `WITH b MATCH (b)…` still fails to plan on DataFusion, and `WITH b AS x` fails semantic analysis. Errors, not wrong answers.
- CI compiles the DataFusion comparison but does not run it.
