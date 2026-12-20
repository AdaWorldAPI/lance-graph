#!/usr/bin/env python3
"""QUACK-02 §10 oracle, revised per Ada's review D.

EQUIVALENT TERMINALS ONLY. The earlier draft compared filter→aggregate
against an additional IN-probe — different computational tasks — and
attributed the delta to SelectionVector transport. That attribution is
withdrawn. This revision compares query shapes whose terminal result is
IDENTICAL (same rows, same sum/count), differing only in whether selected
positions are materialized and carried across an operator boundary:

  Q_direct  SELECT sum(v), count(*) FROM t WHERE v < T
            Predicate consumed inside the scan→aggregate pipeline.

  Q_carried SELECT sum(v), count(*) FROM t
            WHERE rowid IN (SELECT rowid FROM t WHERE v < T)
            The same rows, but their POSITIONS are materialized by the
            inner scan, transported through a hash-table operator, and
            dereferenced by the outer scan. Same terminal, extra transport.

The value-semijoin shape (v IN (SELECT u FROM small)) is kept only as a
SEPARATE, differently-termed workload (it does different work — it probes
values — and is never cited as SV-transport evidence).

Physical plans are captured via EXPLAIN. DuckDB strategies are identified
from the pinned source of the installed version (duckdb 2.0.1):
  src/include/duckdb/common/vector_size.hpp:16-20  STANDARD_VECTOR_SIZE=2048
  src/include/duckdb/common/types/selection_vector.hpp  (SelectionVector)
Note: DuckDB pipelines are vector-at-a-time with a per-vector scratch SV;
the SV is REUSED per pipeline, not allocated per query — matching the
"preallocated reusable" laboratory arm, not the fresh-alloc arm.

Reported, not gated. Run: python3 tests/duckdb/l1_strategy.py
"""

import time

import duckdb

N = 1 << 21
ROUNDS = 9

con = duckdb.connect()
con.execute(f"CREATE TABLE t AS SELECT (random() * 4294967295)::UBIGINT v FROM range({N})")


def med(sql):
    xs = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        xs.append((time.perf_counter() - t0) * 1e3)
    xs.sort()
    return xs[len(xs) // 2]


def explain(label, sql):
    plan = con.execute("EXPLAIN " + sql).fetchall()
    print(f"--- EXPLAIN {label}")
    for _, line in plan:
        for ln in str(line).splitlines():
            s = ln.strip()
            if s and not s.startswith("│") or any(
                k in s for k in ("PROJECTION", "SEQ_SCAN", "HASH_JOIN", "FILTER", "AGGREGATE", "IN", "v <", "rowid")
            ):
                print("   ", s[:110])


print(f"duckdb {duckdb.__version__}, n = {N} rows, medians of {ROUNDS} (ms)")
print(f"{'selectivity':>11} {'k':>9} {'Q_direct':>9} {'Q_carried':>10} {'carried/direct':>14}")

first = True
for den in [64, 16, 4, 2, 1]:
    t = (2**32 - 1) // den
    q_direct = f"SELECT sum(v), count(*) FROM t WHERE v < {t}"
    q_carried = (
        f"SELECT sum(v), count(*) FROM t WHERE rowid IN "
        f"(SELECT rowid FROM t WHERE v < {t})"
    )
    # Assert identical terminals: same rows, same answers.
    a = con.execute(q_direct).fetchone()
    b = con.execute(q_carried).fetchone()
    assert a == b, f"terminal mismatch at 1/{den}: {a} vs {b}"
    k = a[1]
    if first:
        explain("Q_direct", q_direct)
        explain("Q_carried", q_carried)
        first = False
    d = med(q_direct)
    c = med(q_carried)
    print(f"{'1/' + str(den):>11} {k:>9} {d:>9.2f} {c:>10.2f} {c / d:>14.2f}")

print()
print("identity fast path: unfiltered scan vs trivially-true filter (same terminal)")
a = med("SELECT sum(v), count(*) FROM t")
b = med(f"SELECT sum(v), count(*) FROM t WHERE v < {2**32 - 1}")
assert con.execute("SELECT sum(v), count(*) FROM t").fetchone() == con.execute(
    f"SELECT sum(v), count(*) FROM t WHERE v < {2**32 - 1}"
).fetchone()
print(f"no filter {a:.2f} ms; trivially-true filter {b:.2f} ms; ratio {b / a:.2f}")

print()
print("separate workload, NOT SV-transport evidence: value semijoin (different task)")
con.execute("CREATE TABLE small AS SELECT (random() * 4294967295)::UBIGINT u FROM range(4096)")
for den in [64, 4]:
    t = (2**32 - 1) // den
    d = med(f"SELECT sum(v), count(*) FROM t WHERE v < {t}")
    c = med(f"SELECT count(*) FROM t WHERE v < {t} AND v IN (SELECT u FROM small)")
    print(f"  1/{den}: direct {d:.2f} ms; +value-probe {c:.2f} ms (does extra probing work)")
