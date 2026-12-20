#!/usr/bin/env python3
"""QUACK-01 DuckDB oracle.

DuckDB is the semantic oracle for cases.tsv. Expected values are NEVER
hand-edited — regenerate by running this file with a duckdb-equipped
Python:

    python3 tests/duckdb/oracle.py > tests/duckdb/cases_expected.tsv

Encoding (one line per case, tab-separated):
    case_id <TAB> sql <TAB> expected
Scalar results are decimal strings; bag results are the sorted comma list
of values, with one occurrence per multiplicity (e.g. "3,3,7").
"""
import duckdb

FIXTURES = """
CREATE TABLE R(a INTEGER, b INTEGER);
INSERT INTO R VALUES (1,7),(1,7),(1,8),(2,7);
CREATE TABLE S(b INTEGER, y INTEGER);
INSERT INTO S VALUES (7,3),(7,3),(7,4),(8,3);
CREATE TABLE T(x INTEGER);
INSERT INTO T VALUES (0),(5),(NULL),(7);
CREATE TABLE U(x INTEGER);
INSERT INTO U VALUES (1),(1),(2),(3),(3),(3);
CREATE TABLE V(x INTEGER);
INSERT INTO V VALUES (1),(3),(3),(4);
"""

CASES = [
    # id, sql, bag?
    ("q1_bag_multiplicity",
     "SELECT count(*) FROM R JOIN S ON R.b = S.b WHERE R.a = 1 AND S.y = 3", False),
    ("q2_distinct_witnesses",
     "SELECT count(DISTINCT R.b) FROM R JOIN S ON R.b = S.b WHERE R.a = 1 AND S.y = 3", False),
    ("q3_support",
     "SELECT EXISTS(SELECT 1 FROM R JOIN S ON R.b = S.b WHERE R.a = 1 AND S.y = 3)", False),
    ("q4_empty_join",
     "SELECT count(*) FROM R JOIN S ON R.b = S.b WHERE R.a = 99 AND S.y = 3", False),
    ("q5_count_star_vs_count_x",
     "SELECT count(*), count(x), sum(x) FROM T", False),
    ("q6_null_three_valued",
     "SELECT count(*) FROM T WHERE x = 0", False),
    ("q7_union_all",
     "SELECT x FROM U UNION ALL SELECT x FROM V", True),
    ("q8_intersect_all",
     "SELECT x FROM U INTERSECT ALL SELECT x FROM V", True),
    ("q9_except_all",
     "SELECT x FROM U EXCEPT ALL SELECT x FROM V", True),
    # Distribution invisible to support and total: per-witness counts.
    ("q10_per_witness_distribution",
     "SELECT R.b, count(*) FROM R JOIN S ON R.b = S.b WHERE R.a = 1 AND S.y = 3 GROUP BY R.b ORDER BY R.b", False),
]


def main():
    con = duckdb.connect(":memory:")
    con.execute(FIXTURES)
    for case_id, sql, is_bag in CASES:
        rows = con.execute(sql).fetchall()
        if is_bag:
            vals = sorted(str(r[0]) for r in rows)
            expected = ",".join(vals)
        elif len(rows) == 1:
            def enc(v):
                if isinstance(v, bool):
                    return "1" if v else "0"
                return str(v)
            expected = ":".join(enc(v) for v in rows[0])
        else:
            expected = ";".join(
                f"{r[0]}:{r[1]}" for r in rows
            )
        print(f"{case_id}\t{sql}\t{expected}")


if __name__ == "__main__":
    main()
