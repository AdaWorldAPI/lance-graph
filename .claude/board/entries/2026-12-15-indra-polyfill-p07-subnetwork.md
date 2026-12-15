# INDRA polyfill round 7: CoGEx induced subnetworks (IND-P07)

**Status:** MEASURED. The real `indra_cogex` client functions
`indra_subnetwork` and `indra_mediated_subnetwork` executed at CoGEx
`f642c1c` against a local Neo4j 5.26 community server (loopback, auth off),
loaded with the edges the real `DbProcessor` yields for eight statements.
Script in `.claude/harvest/indra-polyfill-crosswalk.md` §13. Witness:
`crates/lance-graph-xlog/tests/indra_p07_subnetwork.rs`.

## Findings

- **One-hop induced subnetwork:** {A, B, C} returns t1, t2, t6, t8; the
  homodimer self-edges are dropped by `n1 <> n2`. Native agrees.
- **Intermediate exclusion is a no-op, now executed.** `NOT n3 IN [ids]`
  compares a node with strings. {A, C}: 12 rows, 6 through a query node,
  including A mediating A → C over its own self-loop. {A, B, C}: 28 rows, 27
  through a query node; the intended `NOT n3.id IN [ids]` returns 1.
- **A Complex mediates itself.** Even the intended form returns
  A → B → C over two of one Complex's ordered-pair edges. Native requires two
  different statements.
- **Bag:** `Complex(A, A)` yields A → A twice, so upstream returns each path
  over it twice (12 rows, 9 distinct for {A, C}).
- **Not load-bearing, by measurement:** grouping the edges on the cube does
  not change the native two-step result, since a self-loop path always has a
  query node as its intermediate. A disable run showed it; the native law
  reads the raw rows and the test asserts its bag repeats nothing.
- **Disable runs, all red:** native admits query-node intermediates (4 fail),
  admits one statement for both hops (2), cube grouping removed (1), adapter
  drops `n1 <> n2` (3).

## Open

- `indra_subnetwork_go` passing `include_db_evidence` to the two-step
  wrappers (a TypeError by reading) is not exercised here.
- The isa/partof `*1..` closure under cycles is the remaining Cypher
  candidate; the same local server can execute it.
