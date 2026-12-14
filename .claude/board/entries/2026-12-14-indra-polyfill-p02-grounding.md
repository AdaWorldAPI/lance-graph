# INDRA polyfill round 3: grounding is not identity (IND-P02)

**Status:** MEASURED. Upstream INDRA executed at the fork pin `7ae3337` for
P2-01..07 and P2-10; P2-08 and P2-09 transcribed from reading only. Witness:
`crates/lance-graph-xlog/tests/indra_p02_grounding.rs`. Design and the
producer/consumer trace: `.claude/harvest/indra-polyfill-crosswalk.md` §9.5.

## Findings

- **Four layers, decided apart on the cube.** Candidate set = distinct
  entities of a mention's CAND bag (`nary_groups`); preference = the first
  bucket by (namespace rank, score rank), reported and never used as identity;
  evidence = CTX rows, applied as an intersection that is reported and never
  filled when empty; identity = the class through stated MAP rows, Resolved
  only for one class. Comparing two mentions is refused unless both resolve.
- **Parity.** Agrees with upstream on P2-02 (ranked preference), P2-04
  (duplicates), P2-05 (namespace preference), P2-07 without a mapping.
  Refused, difference asserted: P2-01 (unranked, position wins upstream),
  P2-03 (equal-rank tie broken by position), P2-06 (ungrounded mentions
  compared by name string). P2-10 with graph context has no reference
  implementation in any of the three repositories.
- **G01 regraded** from defect to undeclared contract: no in-tree INDRA
  biology producer writes a list into `db_refs`.
- **Disable runs, all red:** preference decides identity (4 fail), empty
  context fills (1), tie broken by position (2), mapping ignored (2),
  occurrences counted as candidates (4). Answers are independent of row order.

## Open

- An authoritative cross-namespace mapping (P2-07 uses test-local MAP rows);
  asked on EXO-50 /011, unanswered.
- P2-08/P2-09 upstream values are from reading, not executed (ontology
  resources and Gilda results would be recorded inputs).
