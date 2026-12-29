# E-SQL-TEXT-INTO-QUACK: SQL text over a live table answers as PostgreSQL does, or is refused by name

**Date:** 2026-12-29 · **Status:** MEASURED, reproducible by `crates/lance-graph-live-py/tests/test_sql.py`, a CI job with a PostgreSQL server. EXO-672 and EXO-671 under EXO-670; settles the parser question of `sql-polyfill-r2il-v1.md`. Follows `E-LIVE-LANES-FROM-PYTHON`.

**Question.** Can SQL text reach a live table without a second evaluator, and without quietly meaning something else than in PostgreSQL?

**What was built.** `crates/lance-graph-sql-quack`: `sqlparser` 0.62 without DataFusion, then a translation into Quack's `Draft`. One table, columns or `*`, `WHERE`, `COUNT(*)`, `COUNT(column)`, `GROUP BY` one text column, `$n` parameters. Quack gained flat AND and OR lists (`Predicate::all`, `any`); intake gained `write_bound`, which writes the rows of a bound query into a sink without keeping a selection. `Table.sql` reaches it from Python.

**The rule.** What is answered, PostgreSQL 16.15 answers with the same column names, types and rows. The same text goes to both.

| texts | answered | differs |
|---|---|---|
| generated, 500 per CI run | all | 0 |
| with one or two words dropped, doubled, swapped or put in, about 77,000 over four seeds | 3,446 | 0 |
| each of PostgreSQL's key words in twelve places a name can stand | those PostgreSQL takes as names, or fewer | 0 |

Of 18,516 damaged texts refused under one seed, PostgreSQL answers 287: `ORDER BY`, `LIMIT`, `DISTINCT`, casts and the like.

**What the parser alone would have got wrong.** Each was found by the comparison, not by reading:

- It drops everything after the word `END`: `SELECT * FROM t END WHERE …` lost its `WHERE`.
- It loses the word in `count(*) FILTER AS x`.
- It takes key words as column names: 678 texts, among them `SELECT primary FROM t`.
- It reads `x NOT NULL` as `x IS NOT NULL`, and `count((*))` as `count(*)`.

So the syntax tree is taken apart field by field, without `..`, and the words are checked before the parser sees them.

**Do the tests notice?** 18 guards were removed or turned round one at a time; the crate's own tests fail for each, without a server.

**Stack.** In an optimised build a thread with 1 MiB answers an `IN` list of 20,001 values and a chain of 1,000 `OR`, and refuses 200,000 `OR`, 90,000 parentheses and 90,000 `NOT`. Without optimisation the parser needs up to 4.1 MiB for the same texts (measured on 48 `NOT`), so a server thread needs more there; the test gives it 8 MiB.

**Time.** `sqlparser` 0.62 reads a parenthesis again as a function, a type and more when its content does not parse, once per level: 26 nested `count(` took 27 s, 26 parts of `t.t.t…` took 23 s. So functions other than `count`, `CASE`, `INTERVAL`, `[`, `@` and names of three parts are refused before parsing, and parentheses after a word nest at most eight deep. 1.18 million generated texts of up to 130 parts then took at most 33,088 µs each (reported, not a gate).

**Cost.** From Python, one core, medians of 41 runs in us, reported, not a gate. "By hand" builds the same condition with `col(...)`.

| query | text | by hand |
|---|---|---|
| `count(*) WHERE ok`, one row | 9 | 2 |
| `count(*)`, 20 IPs and a comparison, 200,000 rows | 664 | 571 |
| the same with 1,020 IPs | 1,568 | 1,074 |
| `ip, count(*) GROUP BY ip`, 200,000 rows | 199 | |

**OPEN**

- No `ORDER BY`, `LIMIT`, `DISTINCT`, `HAVING`, join, `SUM`, `MIN`, `MAX`, cast or date literal.
- `AS year`, `AS day` and 37 more labels need quotes: the syntax tree does not say whether `AS` was there.
- A statement is parsed and bound on every call. Nothing is kept between calls.
- No PostgreSQL server, no C function and no Java call uses it yet.
