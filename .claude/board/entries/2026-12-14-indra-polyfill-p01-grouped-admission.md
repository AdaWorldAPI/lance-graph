# INDRA polyfill round 2: qualified identity as a bag of incidences; grouping gap split six ways

**Status:** MEASURED. Upstream INDRA executed at gyorilab/indra `7ae3337`
(still `master`); witnesses on lance-graph `4aba32027`. Details:
`.claude/harvest/indra-polyfill-crosswalk.md` §8.

## Findings

- **IND-P01.** INDRA qualified agent identity is reproduced, without
  hashing, as the bag of incidence rows over one entity identity (MOD/MUT
  bags, ACT/LOC at most one with absence = unknown, BOUND by partner class),
  compared by `Cube::nary_groups`. It agrees with an independent structural
  oracle on 21/21 discriminating pairs and with upstream on 19/21. The two
  differences are upstream defects, both executed: the Conversion
  role-boundary collision (R1) and bound conditions sorted by partner name
  only (R3, order-dependent identity). Cycles are refused. No entity, classid
  or registry entry is minted. Disable runs: set-not-bag and cycle guard both
  go red.
- **Grouping admission.** The grouped maths exists in ndarray, mask-risc and
  Quack; the binding seam returns one scalar per step and refuses sink-writing
  words by name. The single G1 splits into: distinct count (E, already met:
  `KEY_RUNS` through a registered method = 6, executed); pair count (B, needs
  a key-ordered projection; unordered input is refused, executed); per-group
  vectors and returning them (C + D); membership (A at the executor layer);
  grouped sufficient state (B/F).
- **IND-P03 extended.** Surviving evidence membership equals upstream's by
  identity; upstream's duplicate provenance keeps one occurrence chosen by
  input order, the native bucket keeps both; permuted intake gives the same
  buckets.

OPEN: grouped-terminal representation (register owner proposes, operator
approves); upstream report awaiting operator review; recursion beyond two
levels; no ingestion path produces incidence rows.
