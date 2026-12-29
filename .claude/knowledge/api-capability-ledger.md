# API capability ledger (EXO-676, D-HAC-6)

What each outside API reaches, who judged it, and what is refused by name.
Definition: `.claude/plans/helix-api-convergence-01-v1.md`. The Databricks SQL
surface has its own census (EXO-465) and is not repeated here.

**Rule.** `agreed` needs a runnable comparison with an engine we did not write,
`refused` a test that sees the refusal. Anything else is `open`.
`crates/lance-graph-live-py/tests/test_ledger.py` checks that every test and
script named here exists and that no row claims more than it shows.

Paths: `live/` is `crates/lance-graph-live-py/tests/`, `intake/` is
`crates/lance-graph-intake/`, `duck/` is `crates/duckdb-selvec-compat/`, `pg/` is
`crates/pg-parity-harness/`, `sql/` is `crates/lance-graph-sql-quack/`.

| capability | reached from | judged by | state | evidence |
|---|---|---|---|---|
| `=` `<>` `<` `<=` `>` `>=`, `IN`, `LIKE`, `IS NULL`, `AND` `OR` `NOT`, three-valued | Rust, Python | PostgreSQL, DuckDB, DataFusion, NumPy, PyTorch | agreed | `intake/examples/event_rows_parity.rs`, `live/test_conformance.py::judge` |
| a value the column never held | Rust, Python | PostgreSQL, DuckDB, DataFusion | agreed | `live/test_conformance.py::test_the_cases_ask_something` |
| `COUNT(*)`, and per value of a text column | Rust, Python | PostgreSQL, DuckDB, DataFusion, NumPy, PyTorch | agreed | `live/test_conformance.py::test_arrays_agree` |
| row positions | Rust, Python | PostgreSQL, DuckDB, DataFusion | agreed | `live/test_conformance.py::test_postgresql_agrees` |
| SQL text: `SELECT` over one table, `WHERE`, `COUNT`, `GROUP BY` one text column | Rust, Python | PostgreSQL | agreed | `live/test_sql.py::test_generated_text` |
| SQL text with words dropped, doubled, swapped or put in | Rust, Python | PostgreSQL | agreed | `live/test_sql.py::test_damaged_text` |
| each PostgreSQL key word as a name in SQL text | Rust, Python | PostgreSQL | agreed | `live/test_sql.py::test_every_key_word_as_a_name` |
| DuckDB runs its own SQL over live lanes | Arrow C stream | DuckDB | agreed | `live/test_conformance.py::test_duckdb_reads_the_lanes_and_agrees` |
| DataFusion runs its own SQL over live lanes | Arrow C stream | DataFusion | agreed | `live/test_conformance.py::test_datafusion_reads_the_lanes_and_agrees` |
| NumPy reads a lane without a copy | buffer protocol | NumPy | agreed | `live/test_live.py::test_a_lane_is_the_tables_own_memory_and_read_only` |
| three SelectionVector functions | DuckDB C API | DuckDB | agreed | `duck/harness/run.sh` |
| SQL text outside of that: 43 forms | Rust, Python | | refused | `sql/tests/text.rs::what_is_not_answered_is_refused_by_name` |
| changing a table while a lane is borrowed | Python, Arrow | | refused | `live/test_live.py::test_the_table_does_not_change_while_a_lane_is_out` |
| a bare array with missing values or deleted rows | NumPy, Arrow | | refused | `live/test_live.py::test_a_missing_value_or_a_deleted_row_is_never_handed_over_bare` |
| a stale query; ranges over text; NULL inside `IN` | Python | | refused | `live/test_live.py::test_what_has_no_meaning_is_refused` |
| `date` and `timestamp` lanes | Arrow | | refused | `live/test_live.py::test_a_day_lane_reaches_no_arrow_reader` |
| the nine SQL features of `E-EVENT-ROWS-PARITY` | Rust | | refused | `intake/examples/event_rows_parity.rs` |
| a PyTorch tensor that shares a lane | PyTorch | | open | works, but the tensor can write into the table; take a copy |
| DuckDB's C API, 546 functions | C | | open | census below |
| psql, psycopg, asyncpg and pg8000 read a live table | PostgreSQL protocol 3.0 | PostgreSQL 16 | agreed | `live/test_wire.py::test_clients_see_the_same` |
| generated message sequences, valid and broken | PostgreSQL protocol 3.0 | PostgreSQL 16 | agreed | `live/test_wire.py::test_generated_messages` |
| every column type, as text and binary | PostgreSQL protocol 3.0 | PostgreSQL 16 | agreed | `live/test_wire.py::test_every_type_in_both_formats` |
| start-up options that would change an answer; other machines | PostgreSQL protocol 3.0 | | refused | `wire/tests/wire.rs::start_up`, `wire/tests/wire.rs::only_loopback` |
| NULL as a parameter | PostgreSQL protocol 3.0 | | refused | `wire/tests/wire.rs::transactions_portals_and_pages` |
| the catalog (`\d`), SET, SHOW, COPY, cancelling, date parameters | PostgreSQL protocol 3.0 | | open | JDBC, ODBC and BI tools ask for some of these; none was tried |

## DuckDB's C API at v1.5.6

`python3 crates/duckdb-selvec-compat/harness/census.py <duckdb.h> --list` prints one verdict per
function and fails on one that has none.

| verdict | functions | meaning |
|---|---|---|
| same | 3 | our function under DuckDB's name |
| lend | 11 | the Arrow exchange: DuckDB reads our lanes. Shown from Python; the C calls are untried |
| text | 63 | query, prepare, bind: take SQL as text, which `lance-graph-sql-quack` now reads for one table; no C function calls it |
| shape | 204 | results, vectors and values in DuckDB's own memory layout |
| engine | 265 | drive or extend DuckDB itself. Refused: a second executor |

A verdict is a reading of the name, not a comparison. Only `same` was compared.

## What PostgreSQL clients send

Recorded by `crates/pg-parity-harness/clients.py` against PostgreSQL 16.15, for one count
without and one with a parameter.

| client | connect | without parameter | with parameter |
|---|---|---|---|
| psql 16.15 | SSLRequest, Startup 3.0 | Query | Parse, Bind, Describe portal, Execute, Sync |
| psycopg 3.3.11 | the same | `BEGIN`, Query | Parse, Bind, Describe portal, Execute, Sync, `COMMIT` |
| asyncpg 0.32.0 | the same | Parse, Describe statement, Flush; Bind, Execute, Sync | the same |
| pg8000 1.31.8 | the same | Query | Parse, Describe statement, Bind, Execute, each flushed |

- **None of the four asks the catalog anything** to connect or to count. `\d t` in psql
  sends eight catalog queries. JDBC, ODBC and BI tools were not recorded.
- No client states the parameter's type: the server infers it from `ip = $1` and says so.
- asyncpg prepares even a plain query, and wants results in binary.
- So the protocol is small. The step before it exists since `E-SQL-TEXT-INTO-QUACK`: SQL text into Quack.
  The server exists since `E-POSTGRESQL-CLIENTS-ON-LIVE-TABLES`: `lance-graph-pg-wire`,
  `lance_graph_live.serve(tables)` from Python.

## Differences found outside

- DataFusion 55.0.0 and 56.0.0 turn `d <> 'x' AND d LIKE 'x'` into `d = 'x'` when `d` is a
  dictionary column, and return rows that cannot match. Seen on plain pyarrow data:
  `live/test_conformance.py::test_datafusion_gets_a_dictionary_column_wrong_without_us`.
