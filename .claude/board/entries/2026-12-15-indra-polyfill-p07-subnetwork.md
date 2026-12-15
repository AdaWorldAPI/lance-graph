# INDRA polyfill round 7: CoGEx induced subnetworks (IND-P07)

**Status:** MEASURED for the native law; upstream TRANSCRIBED from the Cypher
text of `client/subnetwork.py` (CoGEx `f642c1c`), not executed. Witness:
`crates/lance-graph-xlog/tests/indra_p07_subnetwork.rs`; crosswalk §13.

## Findings

- **One-hop induced subnetwork:** {A, B, C} gives t1, t2, t6, t8; the
  homodimer's self-edges are dropped by `n1 <> n2`. Native agrees.
- **Intermediate exclusion is a no-op.** `NOT n3 IN [ids]` compares a node
  with strings. {A, C}: 12 paths, 6 through a query node, including A
  mediating A → C over its own self-loop. {A, B, C}: 28 paths, 27 through a
  query node; the intended `NOT n3.id IN [ids]` gives 1.
- **A Complex mediates itself.** Even the intended form counts A → B → C
  over two of one Complex's ordered-pair edges. Native requires two
  different statements.
- **Bag:** `Complex(A, A)` yields A → A twice, so upstream counts each path
  over it twice.
- **Disable runs, all red:** native admits query intermediates (3 fail), one
  statement for both hops (2), ends allowed to coincide (3).

## Open

- `indra_subnetwork_go` passing `include_db_evidence` to the two-step
  wrappers (a TypeError by reading) is not exercised here.
