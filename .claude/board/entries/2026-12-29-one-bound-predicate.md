# E-ONE-BOUND-PREDICATE: one bound predicate answers rows, counts and groups; 1,868 of 1,904 cases equal PostgreSQL

**Date:** 2026-12-29 · **Status:** MEASURED, reproducible by `crates/lance-graph-intake/examples/event_rows_parity.rs`. Not a CI gate: CI has no PostgreSQL server and prints SKIP. Claimed on EXO-489; first witness of HELIX-API-CONVERGENCE-01 (EXO-670). Follows `E-EVENT-ROWS-PARITY`.

**Question.** 813 of 1,904 generated cases were refused, 777 of them for two reasons: a count could not take the bound predicate that row lists run, and a value the column never held was an error. Can both go without a row list on the way to a count?

**What changed**

- `Table::count_bound` and `Table::count_by_bound` run the predicate of `positions_bound` under another aggregate. Nothing per row is written: no mask, no positions, no selection. `IS NULL` is a read of the presence plane.
- A binder may name a **vacant code**, the one after the last code issued. Under `=` and `<>`, a literal the domain never held binds to it, and the existing three-valued rewrite does the rest: `=` is FALSE and `<>` TRUE where there is a value, both UNKNOWN where there is none. Only the intake `Table` names one; every other binder still refuses.
- Beside another comparison of the same field, `= vacant` in an `OR` and `<> vacant` in an `AND` change no truth value and are dropped at bind time. The last one stays, because it alone says UNKNOWN.
- `LIKE` was already resolved to dictionary codes at bind time (EXO-342). A pattern that covers more than half of the dictionary now binds to the codes it does not cover.

**Parity.** The same four data sets and seeds as before.

| rows | cases | equal before | equal now | differs | refused now |
|---|---|---|---|---|---|
| 20,000 (seed 7) | 616 | 399 | 607 | 0 | 9 |
| 20,000 (seed 12345) | 616 | 402 | 607 | 0 | 9 |
| 300 (seed 99) | 616 | 261 | 607 | 0 | 9 |
| 200,000 (seed 11) | 56 | 29 | 47 | 0 | 9 |

- The nine refused are the named features of `E-EVENT-ROWS-PARITY`, once per data set.
- 370 counts can also be spelled as a numeric `Filter`; `count_where` and `count_by` give the same answer for each.
- Four wrong answers on purpose are caught, among them UNKNOWN collapsed to FALSE.

**Cost.** 200,000 rows, one core, medians in us of three alternating runs of the old and the new build, reported, not a gate.

| query | before | now | PostgreSQL |
|---|---|---|---|
| count, list of IPs, numeric filter | 1,394 to 1,416 | 1,414 to 1,431 | 10,591 |
| semijoin by user, numeric filter | 1,648 to 1,669 | 1,658 to 1,687 | 11,086 |
| events by user | 342 to 365 | 355 to 371 | 14,913 |
| count, list of IPs, bound first | no such call | 1,473 to 1,543 | 9,615 |
| the same list and 1,000 unknown IPs | refused | 1,899 to 1,911 | 11,344 |
| count, user `IS NULL` | refused | 2 to 3 | 8,649 |
| count, IP `LIKE 'ip-1%'` (over a hundred codes) | refused | 2,663 to 2,696 | 9,393 |
| count, IP `LIKE '%'` | refused | 98 to 100 | 10,326 |

Allocations of one call on an already bound list of IPs: count 506 (136,590 bytes), positions 520 (292,646 bytes). The numeric filter takes 339 (110,101 bytes) with its filter built.

**OPEN**

- A count still allocates per call: the lowered program, and scratch sized to the whole table. As before this change.
- A pattern costs one comparison per covered code, at most half the dictionary. Without the complement `LIKE '%'` took 16,773 us.
