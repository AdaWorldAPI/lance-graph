# INDRA polyfill: duplicate combination runs as a native n-ary composition (IND-P03)

**Status:** MEASURED. Upstream INDRA executed at gyorilab/indra `7ae3337`
(scratch venv, oracle only); native witness
`crates/lance-graph-xlog/tests/indra_p03_dedup.rs` on lance-graph `f5c0a3a4d`,
4/4 pass, disable run (prefix-2 count replaced by occurrence count) turns 3
red. Full crosswalk: `.claude/harvest/indra-polyfill-crosswalk.md`.

## Finding

- INDRA `Preassembler.combine_duplicate_stmts` (group by `matches_key`,
  keep evidence whose key `ev.matches_key() + raw_text + raw_grounding` is
  new within the group) is reproduced by one arity-2 n-ary relation
  (statement, evidence), one row per raw extraction, grouped by
  `Cube::nary_groups`: prefix-1 buckets are the statements, distinct prefix-2
  keys per statement are the surviving evidence. On a 12-extraction
  adversarial fixture upstream gives 6 statements with evidence
  `[5,1,1,1,2,1]`; the native composition gives the same, with each group's
  occurrence list equal to the oracle's.
- The bag is kept: 12 occurrences, support 11. Upstream drops the exact
  duplicate; the cube keeps it beside the deduplication.
- Evidence identity is statement-scoped: a global evidence dedup gives 10
  where upstream keeps 11 (r6 shares r0's evidence key under another
  statement).

## Limits

- Statement and evidence identity are upstream-derived coordinates
  (ADAPTER). Native identity derivation (IND-P01) is not shown; agent state
  has no native coordinate scheme.
- The composition is a cube entry point, not a registered `class :: F###`
  binding: no F### grouping word exists (GAP G1, IND-P10).

## Also recorded

- Upstream `Conversion` identity collides across the `obj_to` / `obj_from`
  boundary (executed: equal `matches_key` and shallow hash for
  `Conversion(a,[b],[X])` and `Conversion(a,[],[b,X])`). Parity refused (R1).

OPEN: G1 allocation; IND-P01 scope; refinement, contradiction, belief and
signed model checking unexecuted (UNVERIFIED).
