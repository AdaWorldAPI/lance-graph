"""Generated conditions over one live table, answered by its bound predicate
and judged by engines we did not write. DuckDB and DataFusion read the table's
own lanes through Arrow; NumPy and PyTorch read them as arrays and get SQL's
three truth values spelled out; PostgreSQL gets the rows when `PGHOST` is set.

LIVE_CASES and LIVE_SEED change the run.
"""

import os
import random
import re

import datafusion
import duckdb
import numpy as np
import pyarrow as pa
import pytest
import torch
from lance_graph_live import Table, col

CASES = int(os.environ.get("LIVE_CASES", "250"))
SEED = int(os.environ.get("LIVE_SEED", "7"))
APPS = ["mail", "Mail", "", "a%b", "a_b", "axb", "o'neil", "über"]
COLUMNS = [
    ("id", "integer"),
    ("ip", "text"),
    ("app", "text"),
    ("a", "integer"),
    ("b", "integer"),
    ("ok", "boolean"),
]


def rows_of(rng, n, first):
    some = lambda v: None if rng.random() < 0.08 else v
    return [
        [
            first + i,
            some(f"ip-{rng.randrange(300)}"),
            some(rng.choice(APPS)),
            some(rng.choice([-(2**31), -1, 0, 1, 2, 2**31 - 1])),
            some(rng.randrange(-3, 4)),
            some(rng.random() < 0.5),
        ]
        for i in range(n)
    ]


def quoted(v):
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    return str(v) if isinstance(v, int) else "'" + v.replace("'", "''") + "'"


def leaf(rng):
    """(condition, SQL, (column, test, value))"""
    ops = {
        "=": lambda c, v: c == v,
        "<>": lambda c, v: c != v,
        "<": lambda c, v: c < v,
        "<=": lambda c, v: c <= v,
        ">": lambda c, v: c > v,
        ">=": lambda c, v: c >= v,
    }
    kind = rng.randrange(6)
    text = rng.choice(["ip", "app"])
    # The last two were never stored.
    known = {"ip": [f"ip-{rng.randrange(300)}"], "app": APPS}[text] + ["nowhere", "ip-"]
    if kind == 0:
        name = rng.choice([c for c, _ in COLUMNS])
        if rng.random() < 0.5:
            return col(name).is_null(), f"{name} IS NULL", (name, "null", None)
        return col(name).is_not_null(), f"{name} IS NOT NULL", (name, "value", None)
    if kind == 1:
        p = rng.choice(["ip-1%", "%", "", "a_b", "%a%", "_%", "ip-__", "%é%", "%ü%", "M%"])
        return col(text).like(p), f"{text} LIKE {quoted(p)}", (text, "like", p)
    if kind == 2:
        vs = [rng.choice(known) for _ in range(rng.randrange(1, 4))]
        sql = f"{text} IN ({', '.join(map(quoted, vs))})"
        return col(text).isin(vs), sql, (text, "in", vs)
    if kind == 3:
        op = rng.choice(list(ops))
        return ops[op](col("a"), col("b")), f"a {op} b", ("a", op, col)
    if kind == 4:
        op, v = rng.choice(["=", "<>"]), rng.random() < 0.5
        return ops[op](col("ok"), v), f"ok {op} {quoted(v)}", ("ok", op, v)
    if rng.random() < 0.5:
        op, v = rng.choice(["=", "<>"]), rng.choice(known)
        return ops[op](col(text), v), f"{text} {op} {quoted(v)}", (text, op, v)
    name, op = rng.choice(["a", "b"]), rng.choice(list(ops))
    v = rng.choice([-(2**31), -2, 0, 1, 2**31 - 1])
    return ops[op](col(name), v), f"{name} {op} {quoted(v)}", (name, op, v)


def tree(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return leaf(rng)
    c, s, e = tree(rng, depth - 1)
    if rng.random() < 0.3:
        return ~c, f"NOT ({s})", ("not", e)
    d, u, f = tree(rng, depth - 1)
    if rng.random() < 0.5:
        return c & d, f"(({s}) AND ({u}))", ("and", e, f)
    return c | d, f"(({s}) OR ({u}))", ("or", e, f)


class Arrays:
    """SQL's truth values as two arrays, TRUE and FALSE; neither is UNKNOWN."""

    def __init__(self, t):
        rows = np.asarray(t.lane("id").values).size
        plane = lambda p: np.unpackbits(np.asarray(p), count=rows, bitorder="little").astype(bool)
        self.live = plane(t.lane("id").live)
        self.has = {c: plane(t.lane(c).present) for c, _ in COLUMNS}
        self.lane = {c: np.asarray(t.lane(c).values) for c, _ in COLUMNS}
        self.words = {
            c: [t.text(c, code) for code in range(t.group_slots(c))] for c in ("ip", "app")
        }

    def codes(self, name, fits):
        return np.isin(
            self.lane[name], [k for k, w in enumerate(self.words[name]) if k and fits(w)]
        )

    def truth(self, e):
        if e[0] == "not":
            yes, no = self.truth(e[1])
            return no, yes
        if e[0] in ("and", "or"):
            (y1, n1), (y2, n2) = self.truth(e[1]), self.truth(e[2])
            return (y1 & y2, n1 | n2) if e[0] == "and" else (y1 | y2, n1 & n2)
        name, test, v = e
        has = self.has[name]
        if test in ("null", "value"):
            yes = has if test == "value" else ~has
            return yes, ~yes
        if test == "like":
            p = "".join({"%": ".*", "_": "."}.get(c, re.escape(c)) for c in v)
            yes = self.codes(name, lambda w: re.fullmatch(p, w, re.DOTALL))
        elif test == "in":
            yes = self.codes(name, lambda w: w in v)
        elif isinstance(v, str):
            yes = self.codes(name, lambda w: w == v) ^ (test == "<>")
        else:
            left, right = self.lane[name], v
            if v is col:
                right, has = self.lane["b"], has & self.has["b"]
            by = {"=": "equal", "<>": "not_equal", "<": "less", "<=": "less_equal"}
            by |= {">": "greater", ">=": "greater_equal"}
            yes = getattr(np, by[test])(left, right)
        return yes & has, ~yes & has


@pytest.fixture(scope="module")
def world():
    rng = random.Random(SEED)
    t = Table("t", 0x2B0A0141, COLUMNS, key="id")
    rows = rows_of(rng, 1500, 1)
    t.append(rows)
    more = rows_of(rng, 700, 1501)
    t.append(more)
    gone = set(rng.sample(range(1, 2201), 150))
    for key in gone:
        t.delete(key)
    rows = [r for r in rows + more if r[0] not in gone]
    cases = [tree(rng, 3) for _ in range(CASES)]
    ours = []
    for c, _, _ in cases:
        q = t.bind(c)
        out = np.zeros(t.group_slots("ip"), np.int64)
        t.count_by("ip", q, out)
        at = np.asarray(t.positions(q))
        ids = np.asarray(t.lane("id").values)[at].tolist()
        groups = {t.text("ip", k): int(n) for k, n in enumerate(out) if n}
        assert t.count(q) == len(ids) == sum(groups.values())
        ours.append((ids, groups))
    return t, rows, cases, ours


def judge(world, ask):
    _, _, cases, ours = world
    wrong = []
    for (_, sql, _), (ids, groups) in zip(cases, ours):
        got = ask(f"SELECT id FROM t WHERE live AND ({sql}) ORDER BY id")
        per = dict(ask(f"SELECT ip, count(*) FROM t WHERE live AND ({sql}) GROUP BY ip"))
        if [r[0] for r in got] != ids or per != groups:
            wrong.append(sql)
    assert not wrong, f"{len(wrong)} of {len(cases)}, first: {wrong[0]}"


def test_the_cases_ask_something(world):
    _, rows, cases, ours = world
    sizes = [len(ids) for ids, _ in ours]
    some = sum(0 < n < len(rows) for n in sizes)
    assert some > CASES // 2 and min(sizes) == 0
    assert any("NOT" in s and "nowhere" in s for _, s, _ in cases)


def test_duckdb_reads_the_lanes_and_agrees(world):
    con = duckdb.connect()
    con.register("t", world[0].arrow(live="live"))
    judge(world, lambda q: con.execute(q).fetchall())


def test_datafusion_reads_the_lanes_and_agrees(world):
    ctx = datafusion.SessionContext()
    ctx.from_arrow(world[0].arrow(live="live"), "lent")
    # Plain text: see the next test.
    plain = ", ".join(f"arrow_cast({c}, 'Utf8') AS {c}" if ty == "text" else c for c, ty in COLUMNS)
    ctx.sql(f"CREATE VIEW t AS SELECT {plain}, live FROM lent").collect()

    def ask(q):
        d = ctx.sql(q).to_pydict()
        return list(zip(*d.values())) if d else []

    judge(world, ask)


def test_datafusion_gets_a_dictionary_column_wrong_without_us():
    """DataFusion 55.0.0 and 56.0.0 turn `d <> 'x' AND d LIKE 'x'` into
    `d = 'x'` on a dictionary column: a row that cannot match comes back. No
    lane of ours is involved. When this fails, DataFusion is fixed and the view
    above can go."""
    ctx = datafusion.SessionContext()
    plain = pa.array(["x", "y", None])
    ctx.from_arrow(pa.table({"p": plain, "d": plain.dictionary_encode()}), "t")

    def ask(c):
        return ctx.sql(f"SELECT p FROM t WHERE {c} <> 'x' AND {c} LIKE 'x'").to_pydict()

    assert not ask("p").get("p")
    assert ask("d")["p"] == ["x"]


@pytest.mark.parametrize("lib", ["numpy", "torch"])
def test_arrays_agree(world, lib):
    t, _, cases, ours = world
    a = Arrays(t)
    slots = t.group_slots("ip")
    code, key = a.lane["ip"], a.lane["id"]
    if lib == "torch":
        code, key = (torch.asarray(x.astype(np.int64)) for x in (code, key))
    for (_, sql, e), (ids, groups) in zip(cases, ours):
        keep = a.truth(e)[0] & a.live
        if lib == "torch":
            keep = torch.asarray(keep)
            per = torch.bincount(code[keep], minlength=slots)
        else:
            per = np.bincount(code[keep], minlength=slots)
        assert key[keep].tolist() == ids, sql
        assert {t.text("ip", k): int(n) for k, n in enumerate(per) if n} == groups, sql


@pytest.mark.skipif("PGHOST" not in os.environ, reason="no PostgreSQL server")
def test_postgresql_agrees(world):
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(autocommit=False) as con, con.cursor() as cur:
        cols = ", ".join(f"{c} {ty}" for c, ty in COLUMNS)
        cur.execute(f"CREATE TEMP TABLE t ({cols}, live boolean DEFAULT true)")
        names = ", ".join(c for c, _ in COLUMNS)
        with cur.copy(f"COPY t ({names}) FROM STDIN") as copy:
            for row in world[1]:
                copy.write_row(row)
        judge(world, lambda q: cur.execute(q).fetchall())
        con.rollback()
