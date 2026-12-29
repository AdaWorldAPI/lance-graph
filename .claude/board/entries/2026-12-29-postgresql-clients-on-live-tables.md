# E-POSTGRESQL-CLIENTS-ON-LIVE-TABLES: psql, psycopg, asyncpg and pg8000 read a live table as if it were PostgreSQL

**Date:** 2026-12-29 · **Status:** MEASURED, reproducible by `crates/lance-graph-live-py/tests/test_wire.py`, a CI job with a PostgreSQL server. EXO-672 under EXO-670. Follows `E-SQL-TEXT-INTO-QUACK`.

**Question.** Can an unchanged PostgreSQL client ask a live table, without a second evaluator and without being told something PostgreSQL would not say?

**What was built.** `crates/lance-graph-pg-wire`: PostgreSQL's protocol 3.0 on the standard library, one thread per client. A statement goes through `lance-graph-sql-quack` to the table's own `BoundQuery`; the server evaluates nothing. An answer is encoded while the table is held and sent after it is released, so a client that does not read holds up nobody. From Python: `lance_graph_live.serve(tables)`.

**The rule.** The same bytes go to PostgreSQL 16.15 and to us. What we answer, PostgreSQL answers with the same messages, SQLSTATE and transaction state. We may refuse more, with `0A000`. Table and column numbers of the catalog and the wording of errors are left out of the comparison.

**Result.** Twelve seeds, 71,989 generated message batches compared, none differs; 11 more were refused by us. They hold whole prepared queries and broken ones: wrong names, types, counts, formats, pages, failed transactions. Four clients see the same rows and types on both.

**What the comparison taught.**

- A `Bind` whose values do not read leaves an empty portal behind, and inside a transaction it can still be described and run.
- The type of a parameter in an `IN` list is the widest integer in the list, not the column's.
- `COMMIT` of a failed transaction says `ROLLBACK`.
- A full page is always "suspended", also when nothing follows.

**PostgreSQL 16.15 can crash here.** `BEGIN`, a failing `DEALLOCATE nope`, one more statement, then `Execute` of the unnamed portal ends a server process with signal 11, and all sessions with it. The generated test therefore uses no old portal in a failed transaction.

**Refused, on purpose.** Other machines (there is no password and no TLS), `SET`, `SHOW`, `COPY`, the catalog and so `\d`, NULL and date parameters, cancelling, more than one statement in a text, more than 100 clients.

**Do the tests notice?** 18 guards were removed or turned round one at a time; the crate's own tests fail for each, without a PostgreSQL server.

**Cost.** 200,000 rows, one client, medians in us, reported, not a gate. psycopg asks both servers; PostgreSQL without an index and without parallel workers, over a local socket.

| query | wire | `Table.sql` | PostgreSQL |
|---|---|---|---|
| no row | 110 | 39 | 7,656 |
| `count(*)`, 20 IPs and a comparison | 753 | 593 | 14,520 |
| `GROUP BY ip`, 301 groups | 343 | 186 | 20,539 |
| all rows | 155,374 | 107,672 | 142,086 |

An index would change PostgreSQL's first two rows. Sending every row is no faster than PostgreSQL.
