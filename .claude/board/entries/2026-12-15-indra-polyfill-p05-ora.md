# INDRA polyfill round 5: CoGEx over-representation table (IND-P05)

**Status:** MEASURED. Upstream `_prepare_hypergeometric_test` and `_do_ora`
executed at CoGEx `f642c1c`; script in
`.claude/harvest/indra-polyfill-crosswalk.md` §11. Witness:
`crates/lance-graph-xlog/tests/indra_p05_ora.rs`.

## Findings

- **The callers trim each target set to the background but not the query**
  (`discrete.py:191-226` and siblings). A query gene outside the background
  counts as "in the query, not in the target". Executed: background {g1..g4},
  target {g1, g2}, query {g1, x, y, z} gives `[[1, 3], [1, -1]]`, and
  `fisher_exact` raises `ValueError: All values in table must be
  nonnegative`.
- **The universe is `len(background_gene_ids)` over the caller's list** while
  the trimming uses a `frozenset`, so a repeated background gene enlarges the
  universe (from reading).
- **Native law:** the background applies once to query, target and universe;
  every cell is non-negative and the cells sum to the distinct background.
  Parity holds whenever the query lies inside the background.
- **Disable runs, all red:** native does not trim the query (2 fail), native
  universe from the list length (1), the adapter ignores the background on
  the target (1), the adapter's universe made distinct (1).

## Open

- Fisher, Benjamini–Hochberg and the -log10 columns are float statistics; not
  in scope (GAP).
