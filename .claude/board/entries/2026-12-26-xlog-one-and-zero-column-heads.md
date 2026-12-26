# `xlog-cube` dropped the stored facts of a one-column head on its row path

**Date:** 2026-12-26 · **Status:** TEST-PINNED, fixed in xlog#26 (D-XCPU-2A).

A host can store facts for a predicate that also has rules. For a one-column
predicate the executor kept them only when the rules ran as a set expression.
On the row path, and when a component had to run a second time, they were
dropped and the rule was still reported as run: with `h = {9}` stored,
`h(X) :- d(X, _).` answered `{1}`. The census did not see it, because no corpus
program states facts for a one-column head whose rules leave the set path.

The same change admits one-column heads over any admitted body, and
zero-column relations as one truth each, evaluated before the rule that reads
them. Measured by `census-9fa7649.tsv`: 5 rules move from refused to agreeing
with the naive evaluator and Datafrog, none the other way.

Still refused by name: a zero-column relation inside a recursive component, and
three-column base relations (D-XCPU-2B).
