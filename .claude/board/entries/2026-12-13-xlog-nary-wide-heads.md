# 2026-12-13 — XLOG wide heads on the cube: 49 refused-on-data rules now agree (D-XLOG-NARY-1/2)

**Status:** MEASURED. **Plan:** `.claude/plans/xlog-nary-dr-presence-v1.md`. **Linear:** EXO-377 (W4).

**Built.**
- lance-graph #2362: an n-ary relation is `k` coordinate lanes at one row ordinal, read through `CartesianLaw`. `k = 2` equals `x · n + y`.
- lance-graph #2363: per-column DR axes; refusal of a stale law and of more than `u32::MAX` rows.
- xlog#20 (`2bcb918`): xlog-cube adds heads wider than two with `Cube::add_nary_relation`. A wide atom is refused as a recipe leaf.

**Measured.** Census over the XLOG integration suite at xlog `2bcb918` (`crates/xlog-coverage-probe/census-2bcb918.tsv`):
- 243 rules;
- oracle-agrees 122 → **171**;
- refused-on-data 49 → **0**;
- refused 72, unchanged;
- 0 oracle disagreements;
- Datafrog agrees on all 171.

The 49 rows are the recursive SCCs through `tri`, `echo`, `cyc`, `clique5`, `r1`/`r2`, `p` and `e1`. One refused rule (`local_order`) changed only its reason, to `WideAtom`.

**OPEN.**
- The 49 run with the host loop (`host_loop` true): semi-naive rounds re-add the delta and full relations each round. View continuation (W2) is what removes that.
- A wide head is read back by `materialize_nary`, so its rows are built at the edge each round. A join over a wide atom is refused, not answered.
- The refused-on-data rung has no fixture any more. Its ladder test now pins the ternary SCC as oracle-agrees, and a shape refused only over data has not been found.
