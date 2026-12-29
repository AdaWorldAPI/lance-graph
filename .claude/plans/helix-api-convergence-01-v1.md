# helix-api-convergence-01-v1 — shared semantics across external APIs, without shared materialization

**Status:** DEFINITION, opened by the owner 2026-12-29. Umbrella: EXO-670. It authorizes no
implementation of its own. First witness IMPLEMENTED: board entry `E-ONE-BOUND-PREDICATE`.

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
| D-HAC-1 | DuckDB API | EXO-671 | lab crate `duckdb-selvec-compat`: three C API functions |
| D-HAC-2 | PostgreSQL external API | EXO-672; rows are EXO-371 | row values and their spelling; no wire protocol |
| D-HAC-3 | Python bindings, external conformance harness | EXO-673 | `lance-graph-python` (DataFusion path only), `pg-parity-harness` |
| D-HAC-4 | NumPy | EXO-674 | nothing |
| D-HAC-5 | PyTorch | EXO-675; operator names are EXO-152 | nothing |
| D-HAC-6 | capability ledger | EXO-676; the Databricks surface is EXO-465 | first rows from the parity cases |

## The first witness

One `BoundQuery` on an intake `Table`, three answers, each folded from the resident lanes and
presence planes:

| call | answer | written on the way |
|---|---|---|
| `positions_bound` / `select_bound` | rows | the keep mask, then positions |
| `count_bound` | one number | nothing per row |
| `count_by_bound` | one number per group | the caller's group slots |

## OPEN

- Whether a live table is reached from Python through the existing crate or a thin new one (EXO-673).
- How long a borrowed lane may live outside its frame, and how a missing value leaves with it (EXO-674).
