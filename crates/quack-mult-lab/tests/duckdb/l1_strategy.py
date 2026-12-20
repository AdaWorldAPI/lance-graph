#!/usr/bin/env python3
"""QUACK-02 §10 oracle: DuckDB's actual selection strategies, measured.

Two query shapes over one 2^21-row column at swept selectivities:

  Q_fused   SELECT sum(v), count(*) FROM t WHERE v < T
            The filter's selection is consumed INSIDE the scan→aggregate
            pipeline. DuckDB still carries a SelectionVector between the
            filter and the aggregate within each STANDARD_VECTOR_SIZE=2048
            vector, but no position data ever leaves the pipeline.

  Q_carry   SELECT count(*) FROM t WHERE v < T AND v IN (SELECT u FROM small)
            The selection must cross into a hash-table probe: positions are
            carried, dereferenced again (the values feed the probe), and the
            join's own selection rides on top. Cost grows with k, not n.

Reported, not gated. Run: python3 tests/duckdb/l1_strategy.py
"""

import duckdb

N = 1 << 21
ROUNDS = 7

con = duckdb.connect()
con.execute(f"CREATE TABLE t AS SELECT (random() * 4294967295)::UBIGINT v FROM range({N})")
con.execute("CREATE TABLE small AS SELECT (random() * 4294967295)::UBIGINT u FROM range(4096)")

print(f"duckdb {duckdb.__version__}, n = {N} rows, medians of {ROUNDS} (ms)")
print(f"{'selectivity':>11} {'k':>9} {'Q_fused':>9} {'Q_carry':>9} {'carry/fused':>11}")

for den in [64, 16, 4, 2, 1]:
    t = (2**32 - 1) // den
    k = con.execute(f"SELECT count(*) FROM t WHERE v < {t}").fetchone()[0]
    import time
    def med(sql):
        xs = []
        for _ in range(ROUNDS):
            t0 = time.perf_counter()
            con.execute(sql).fetchall()
            xs.append((time.perf_counter() - t0) * 1e3)
        xs.sort()
        return xs[len(xs) // 2]
    q_f = med(f"SELECT sum(v), count(*) FROM t WHERE v < {t}")
    q_c = med(f"SELECT count(*) FROM t WHERE v < {t} AND v IN (SELECT u FROM small)")
    print(f"{'1/'+str(den):>11} {k:>9} {q_f:>9.2f} {q_c:>9.2f} {q_c/q_f:>11.2f}")

print()
print("identity fast path: unfiltered scan vs fully-selected scan")
import time
def med(sql):
    xs = []
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        xs.append((time.perf_counter() - t0) * 1e3)
    xs.sort()
    return xs[len(xs) // 2]
a = med("SELECT sum(v), count(*) FROM t")
b = med(f"SELECT sum(v), count(*) FROM t WHERE v < {2**32 - 1}")
print(f"no filter {a:.2f} ms; trivially-true filter {b:.2f} ms; ratio {b/a:.2f}")
