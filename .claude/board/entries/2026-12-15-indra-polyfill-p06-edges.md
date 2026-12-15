# INDRA polyfill round 6: CoGEx statement → graph edges (IND-P06)

**Status:** MEASURED. Upstream `DbProcessor.get_relations` executed at CoGEx
`f642c1c` on a nine-statement fixture, the processor loaded without the
`sources` package `__init__` (which imports every processor, one of which
fetches S3 resources at import). Script in
`.claude/harvest/indra-polyfill-crosswalk.md` §12. Witness:
`crates/lance-graph-xlog/tests/indra_p06_edges.rs`.

## Findings

- **Ten edges executed;** the parity adapter reproduces them in yield order.
- **Homodimer:** Complex(A, A) yields the self-edge A → A twice for one
  statement (`itertools.permutations` over a list with a repeated member).
  Native: a statement's pair view is a set, so once; multiplicity stays in the
  member rows.
- **Empty grounding:** CoGEx's own namespace walk (`get_ag_ns_id`) takes the
  first namespace present even when its id is empty, so an agent with HGNC `''`
  and UP `P1` becomes the node `HGNC:`. INDRA's `get_grounding` skips empty
  ids (IND-P02 G06) and gives UP:P1: the two layers ground one agent
  differently.
- **Policy, not defect:** the three-member Complex cap; statements without an
  edge (Conversion, fewer than two real agents, any ungrounded agent) are kept
  natively as role rows with a reason.
- **Disable runs, all red:** native keeps empty ids (1 fail), drops the
  homodimer self-pair (2), loses the ungrounded refusal (1), counts member rows
  as a bag (2).

## Open

- The induced-subnetwork query (`client/subnetwork.py`) is Cypher and needs
  Neo4j; its intermediate-exclusion no-op (`NOT n3 IN [ids]`) stays a
  reading-only finding.
