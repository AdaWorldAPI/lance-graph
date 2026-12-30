# Predictions for the second round, written before the runs (2026-12-27)

1. A non-recursive rule has a linear form (how many bindings support each key and value). Its signed
   difference, taken term by term with NEW rows before the changed atom and OLD rows after it, equals the
   recomputed form for every shape: self-join, hop chain, dedup, negation, min. 0 wrong.
2. The same terms with OLD rows everywhere (no mixed term) are wrong for the self-join and right for the hop chain
   only when the kept vector and the edges do not change together. So: wrong for the chain too, but less often.
3. Guard silent (no term has a row) implies no change: 0 violations. Guard firing with no change happens; most often
   behind a dedup or min, least for a plain count.
4. A recursive fixpoint gets a guard but no difference: counting supports keeps rows alive on a cycle that has lost
   its way in. At least one wrong row in the random runs.
5. odoo: with a DELETE treated as touching everything, the wrong reuses drop from 3 to 0, and reuse stays above the
   version key.
