# Joins over three-column relations run into the eight-variable limit

**Date:** 2026-12-26 · **Status:** MEASURED (`census-01ccb42.tsv`), xlog#27 (D-XCPU-2B).

A wide atom is read as one hidden row variable plus one pair relation per
column. That keeps the columns of a row together and needs nothing new in the
cube, but each wide atom costs one of the body's eight variables.

Result: 4 more rules agree with the naive evaluator and Datafrog. Not reached:

- `support_2` (two files): seven named variables and four wide atoms make eleven
  variables. The rules and queries that depend on it stay refused with it.
- `user_perm`: its head keeps three of four variables, which is D-XCPU-2E.

**Open:** whether to raise the limit in the cube, or to join a wide atom on its
row without spending a variable. Not measured.

Two checks the work added: rows given at another width than the plan's are now
refused (they would have made the relation silently empty), and the probe no
longer counts a fact the cube cannot hold as a disagreement.
