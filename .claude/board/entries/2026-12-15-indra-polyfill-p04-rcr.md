# INDRA polyfill round 4: CoGEx reverse causal reasoning (IND-P04)

**Status:** MEASURED. Upstream CoGEx executed at the fork pin `f642c1c` with a
fake client (`collect_genes_with_confidence`, `filter_gene_set_confidences`,
`reverse_causal_reasoning`); script embedded in
`.claude/harvest/indra-polyfill-crosswalk.md` §10. Witness:
`crates/lance-graph-xlog/tests/indra_p04_rcr.rs`.

## Findings

- **Parity adapter reproduces upstream exactly.** Correct / incorrect /
  ambiguous per regulator, without and with the confidence filter.
- **Three upstream readings differ from the native law, each executed:**
  - confidence: the maximum belief and the maximum evidence count are taken
    separately per (regulator, sign, gene), so a gene passes although no
    single statement meets both thresholds (A: g1 from (0.9, 1) and
    (0.2, 5));
  - size: `|pos| + |neg|` counts a gene in both sets twice, so D is scored on
    three distinct genes against a minimum of four;
  - tally: "ambiguous" merges conflicting evidence and no evidence.
- **Disable runs, all red:** independent maximum replaced by per-statement
  (2 fail), summed size replaced by distinct (2), conflict counted as correct
  (4), per-statement filter ignoring evidence (2). Answers are independent of
  row order.

## Open

- The binomial p-values are float statistics; not in scope (GAP).
- Whether the native law should be "per statement" is a proposal; upstream's
  docstring says "the minimum belief for a relationship", which does not settle
  it.
