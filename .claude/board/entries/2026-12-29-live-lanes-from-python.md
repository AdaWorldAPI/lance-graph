# E-LIVE-LANES-FROM-PYTHON: five outside engines read a live table's own lanes and agree with its bound predicate

**Date:** 2026-12-29 · **Status:** MEASURED, reproducible by `crates/lance-graph-live-py/tests`, a CI job with a PostgreSQL server. Second witness of HELIX-API-CONVERGENCE-01 (EXO-670); covers EXO-673, EXO-674, EXO-675, EXO-676 and the first steps of EXO-671 and EXO-672. Follows `E-ONE-BOUND-PREDICATE`.

**Question.** Can engines we did not write read a live intake table where it lies, and do they then give the answers the table gives?

**What was built.** `crates/lance-graph-live-py`, a thin Python crate outside the workspace. Conditions are Quack's `Predicate`; answers come from `count_bound`, `count_by_bound` and `positions_bound`; lanes are borrowed through the table's DT64 binding. No evaluator, no contract change, no change to intake.

**One memory, several shapes**

| reader | gets | copied |
|---|---|---|
| NumPy | a read-only array over the lane; presence and live planes as bits | nothing |
| DuckDB, DataFusion, pyarrow (Arrow C stream) | integer lanes, text codes as dictionary keys, presence as the validity bitmap, the live plane as a boolean column | boolean columns, one bit per row; each distinct string once |
| PyTorch | a copy | the lane: it has no read-only tensor |

- Arrow's validity bitmap and our presence plane have the same bit order, so the plane is lent as it is. The tests compare the addresses.
- While a lane is out, `append` and `delete` are refused. A consumer may give it back on any thread.
- A bare array is refused once a value is missing or a row is deleted.

**Agreement.** Generated nested conditions with NULL, `''`, unseen values, `LIKE` and field against field, over 2,200 rows of which 150 are deleted. Each is asked for rows, a count and a count per IP. 250 cases run in CI; 3,000 more ran once (seeds 1, 2, 3).

| judge | reads | differs |
|---|---|---|
| PostgreSQL 16.15 | the rows | 0 |
| DuckDB 2.0.1 | our lanes | 0 |
| DataFusion 56.0.0 | our lanes, text as plain strings | 0 |
| NumPy 2.5.5, PyTorch 2.16.0 | our lanes; the three truth values spelled out in the test | 0 |

Seven guards were removed one at a time; a test failed each time.

**Found on the way.** DataFusion answers `d <> 'x' AND d LIKE 'x'` wrongly when `d` is a dictionary column: it becomes `d = 'x'`. Plain pyarrow data shows it, in 55.0.0 and 56.0.0.

**OPEN**

- SQL as text has no way into Quack. PostgreSQL clients and 63 of DuckDB's C functions wait for it; the clients themselves ask for little (`.claude/knowledge/api-capability-ledger.md`).
- `date` and `timestamp` lanes do not leave through Arrow.
- `count_by` counts into its own slots and copies them into the caller's array.
