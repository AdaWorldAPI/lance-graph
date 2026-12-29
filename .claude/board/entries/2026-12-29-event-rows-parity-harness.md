# E-EVENT-ROWS-PARITY: generated queries over a live table agree with four engines, and the gaps have names

**Date:** 2026-12-29 · **Status:** MEASURED, reproducible by `crates/lance-graph-intake/examples/event_rows_parity.rs` and `event_rows_engines.py`. Not a CI gate: CI has no PostgreSQL server and prints SKIP. Claimed on EXO-489.

**Question.** Does Quack over a live intake `Table` give SQL's answers for queries nobody picked by hand, what can it not express, and what does it cost against engines that also read from memory?

**Parity.** Random predicates (`=`, `<>`, ranges, `IN`, `LIKE`, `IS NULL`, two columns, AND / OR / NOT, three deep) over a table that was built, appended to twice and deleted from. NULL in every column but the key, `''`, mixed case, `%` and `_` in values, repeated events, a flagged list with repeats and a NULL.

| rows | cases | Quack equals PostgreSQL | differs | refused |
|---|---|---|---|---|
| 20,000 (seed 7) | 616 | 399 | 0 | 217 |
| 20,000 (seed 12345) | 616 | 402 | 0 | 214 |
| 300 (seed 99) | 616 | 261 | 0 | 355 |
| 200,000 (seed 11) | 56 | 29 | 0 | 27 |

DuckDB 2.0.1, DataFusion 55.0.0 and an unmodified OpenObserve v0.92.2 equal PostgreSQL on all of these cases, the ones Quack refuses included. Three wrong answers on purpose (repeats dropped, NULL kept, deleted rows kept) are each caught, and so are two corrupted reference answers on the engine side.

**What a live table refuses**

- In generated queries: a literal the column never held (SQL: no rows); `IS NULL` and `LIKE` under `count_where` and `count_by`, whose numeric filter has no spelling for them.
- By name, one case each: `COUNT(DISTINCT)` alone and per group, `GROUP BY` two columns or an integer, `SUM` / `MIN` / `MAX` alone and `SUM` per group, a join's size per group, `CUBE`, `NOT IN` a list with NULL.

**Cost.** 200,000 rows, one 2.30 GHz Xeon core, medians in us, reported, not a gate. "Coded" is ENUM in DuckDB and dictionary arrays in DataFusion, the closest to Quack's lanes.

| query | Quack | PostgreSQL | DuckDB | DataFusion | DuckDB coded | DataFusion coded | OpenObserve |
|---|---|---|---|---|---|---|---|
| count, list of IPs | 1,196 | 9,501 | 5,703 | 2,005 | 3,645 | 1,424 | 15,000 |
| count, app and code | 50 | 9,889 | 2,745 | 2,028 | 951 | 1,382 | 13,000 |
| semijoin by user | 1,418 | 10,380 | 7,747 | 2,486 | 4,109 | 2,889 | 21,000 |
| anti-join by user | 1,583 | 16,649 | 27,537 | 5,444 | 16,196 | 6,930 | 23,000 |
| join with repeats, by user | 1,525 | 12,277 | 8,167 | 2,991 | 2,063 | 3,998 | 42,000 |
| events by user | 360 | 14,195 | 4,068 | 2,821 | 1,357 | 5,221 | 13,000 |
| self join, by groups | 175 | 16,235 | 3,886 | 3,630 | 1,424 | 4,156 | 13,000 |

- A filter over a list is Quack's expensive part: 31 listed IPs are 31 comparisons per row. There the lead over the best other engine is 1.2 to 1.8 times.
- A self join written as a join makes the others build every pair (128,032 us and up). Quack sums squares, so only the row "by groups" compares the same work.
- Quack's time starts at the literals. The others' include parsing and planning SQL, and for DuckDB and DataFusion handing the rows to Python. PostgreSQL's is its own execution time with its default parallelism, OpenObserve's its own `took` in whole thousands of us with its default threads.
- Quack is built with optimisation level 3 and no link-time optimisation.

**OPEN**

- One machine, synthetic data, one table shape.
