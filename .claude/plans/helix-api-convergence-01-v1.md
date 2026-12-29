# helix-api-convergence-01-v1 — shared semantics across external APIs, without shared materialization

**Status:** DEFINITION, opened by the owner 2026-12-29. Umbrella: EXO-670. It authorizes no
implementation of its own. First witness IMPLEMENTED: board entry `E-ONE-BOUND-PREDICATE`.
Second: `E-LIVE-LANES-FROM-PYTHON`. What is shared, refused and open, row by row:
`.claude/knowledge/api-capability-ledger.md`.

**DECISION (owner, 2026-12-29).** "Unify predicate semantics, not row materialization." The goal is
"shared semantics across different external APIs without forcing shared materialization strategies".
SCOPE: every API below. Existing issues are reused and linked; their scope does not change.

## What converges, and what does not

- **One meaning.** What `NULL`, `<>`, `LIKE` or an unknown value mean is decided once. An answer
  never depends on which API asked.
- **Many shapes.** A row list, a mask, a count, groups, a tensor: each consumer keeps the form it
  needs. None is built on the way to another.
- **Named refusals.** What is not supported is refused by name, never approximated.
- **An outside judge.** A capability counts as shared when a reference we did not write agrees on
  generated cases.

## Targets

| D-id | target | issue | exists today |
|---|---|---|---|
| D-HAC-0 | SQL parity of Quack on live tables | EXO-489 (claims, results), EXO-126, EXO-342 | first witness |
| D-HAC-1 | DuckDB API | EXO-671 | lab crate `duckdb-selvec-compat`: three C API functions, a verdict for all 546 (`harness/census.py`); DuckDB reads live lanes through Arrow |
| D-HAC-2 | PostgreSQL external API | EXO-672; rows are EXO-371 | row values and their spelling; what four clients send (`pg-parity-harness/clients.py`); SQL text (`lance-graph-sql-quack`); a server for protocol 3.0 (`lance-graph-pg-wire`) |
| D-HAC-3 | Python bindings, external conformance harness | EXO-673 | `lance-graph-live-py` (live tables), `lance-graph-python` (DataFusion path only), `pg-parity-harness` |
| D-HAC-4 | NumPy | EXO-674 | lanes and planes borrowed, read-only |
| D-HAC-5 | PyTorch | EXO-675; operator names are EXO-152 | reads a copy, judges counts |
| D-HAC-6 | capability ledger | EXO-676; the Databricks surface is EXO-465 | the ledger, checked by a test |

## The first witness

One `BoundQuery` on an intake `Table`, three answers, each folded from the resident lanes and
presence planes:

| call | answer | written on the way |
|---|---|---|
| `positions_bound` / `select_bound` | rows | the keep mask, then positions |
| `count_bound` | one number | nothing per row |
| `count_by_bound` | one number per group | the caller's group slots |

## Settled 2026-12-29

- **DECISION: a live table is reached from Python through its own thin crate,
  `lance-graph-live-py`.** BASIS: `lance-graph-python` binds the DataFusion path and links
  DataFusion and Tokio; a live table needs neither.
- **DECISION: a borrowed lane blocks change, it does not go stale.** While a lane is out,
  `append` and `delete` are refused with `BufferError`, as Python's `bytearray` refuses to
  resize while exported. BASIS: NumPy cannot be told that memory moved. REVISIT WHEN a writer
  may not wait for a reader.
- **DECISION: absence leaves beside the values, or the values do not leave.** The presence
  and live planes are lent as bits. A bare array is refused once a value is missing or a row
  is deleted. Arrow has a place for both: a validity bitmap, and a named boolean column.
- **DECISION: PyTorch copies.** It has no read-only tensor, so one that shares a lane could
  write into it.

- **DECISION: SQL text goes through `lance-graph-sql-quack`** into Quack's `Draft`. Owner's
  go, 2026-12-29. What it answers, PostgreSQL answers the same; everything else is refused by
  name. BASIS: board entry `E-SQL-TEXT-INTO-QUACK`.
- **DECISION: live tables have their own small PostgreSQL server, `lance-graph-pg-wire`.**
  Owner's go, 2026-12-29. Standard library only, read only, this machine only, since nobody is
  asked for a password. The earlier "no pgwire" notes are about other crates (callcenter,
  foundry) and stand. REVISIT WHEN another machine has to connect: that needs passwords and TLS.
  BASIS: board entry `E-POSTGRESQL-CLIENTS-ON-LIVE-TABLES`.

## OPEN

- No C entry point calls the text front end yet.
- The server knows no catalog; JDBC, ODBC and BI tools were not tried.
- DuckDB's Python relational API has no census.
