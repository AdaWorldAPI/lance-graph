# INDRA polyfill: P01–P08 rewritten as native folds

**Status:** MEASURED. All eight witnesses under
`crates/lance-graph-xlog/tests/indra_p0*.rs` rewritten; 56 tests pass;
14 disable runs, all red. Crosswalk §15.

## What was wrong

The native halves first shipped row-shaped, against `CLAUDE.md` (no tuple
sets, no decoded rows, folds only) and the classid ON/DO doctrine (no
predicate column; one relation per class reading):

- P01, P02, P04, P05, P06 kept a tag, role or kind column in one relation;
  P07 kept a statement column on its edges.
- Native answers were tuple sets (`BTreeSet`, `Vec<(…)>`) decoded from
  group buckets or `Closure::contains` loops; P07's two-step path was a
  nested loop in Rust.
- P07 and P08 used a local Neo4j server as the CoGEx oracle: JSON statement
  strings, Bolt, Cypher text built per query. That oracle is removed; the
  CoGEx rows are now pinned as transcribed from the Cypher text.

## What they are now

| witness | relations and sets | folds |
|---|---|---|
| P01 | one n-ary relation per dimension and role, owner last | `nary_groups` keys and group sizes |
| P02 | CAND, CTX, MAP; candidate rows as SoA lanes | `set_mask` (`reach`), `column_counts`; `MinI32`, `ScatterOrU32` |
| P03 | statement → evidence | `column_counts`, closure rows, column support |
| P04 | positive and negative statements as SoA lanes; observed up/down masks | `ScatterOrU32`, `GroupReduce MaxI32`, mask popcounts |
| P05 | query, target, background as stored sets | `set_mask` popcounts |
| P06 | one relation per role and per namespace; kinds and empty ids as sets | `set_mask` (`reach`, `reach_back`), `column_counts` |
| P07 | one relation per statement; the query and its complement as sets | `restrict` + `column_counts`, `join` + `join_size` |
| P08 | hierarchy, its reversed reading, `xref` | closure rows, `reach` minus the start |

Expected values are masks and counts at the same positions. Upstream values
are unchanged.

## Open

- The Cypher bag reading of P08 (one row per path) is not a fold and is not
  reproduced.
