"""SQL text, given word for word to PostgreSQL and to `Table.sql`.

The rule: what `Table.sql` answers, PostgreSQL answers with the same column
names, types and rows. It may refuse what PostgreSQL answers, never the other
way round. LIVE_CASES and LIVE_SEED change the run.
"""

import datetime
import os
import random
from collections import Counter

import pytest
from lance_graph_live import Table
from test_conformance import APPS, CASES, COLUMNS, SEED, quoted, rows_of

NAMES = [c for c, _ in COLUMNS]
OPS = ["=", "<>", "!=", "<", "<=", ">", ">="]


def spelled(rng, name):
    """A column as text may write it."""
    return rng.choice(
        [name, name, name.upper(), f'"{name}"', f"t.{name}", f"({name})", f" {name}\n"]
    )


def number(rng):
    return str(rng.choice([-(2**31), -2, -1, 0, 1, 2, 2**31 - 1]))


def a_test(rng):
    """One test; the reader needs no parentheses around it."""
    c = lambda *names: spelled(rng, rng.choice(names))
    word = lambda: quoted(rng.choice([f"ip-{rng.randrange(300)}", "nowhere", *APPS]))
    neg = rng.choice(["", "NOT "])
    return rng.choice(
        [
            lambda: f"{c('ip', 'app')} {rng.choice(OPS[:3])} {word()}",
            lambda: f"{word()} {rng.choice(OPS[:3])} {c('ip', 'app')}",
            lambda: f"{c('a', 'b', 'id')} {rng.choice(OPS)} {number(rng)}",
            lambda: f"{number(rng)} {rng.choice(OPS)} {c('a', 'b')}",
            lambda: f"{c('a')} {rng.choice(OPS)} {c('b')}",
            lambda: f"{c('ok')}",
            lambda: f"{c('ok')} {rng.choice(OPS[:3])} {rng.choice(['true', 'FALSE'])}",
            lambda: f"{c(*NAMES)} {rng.choice(['IS NULL', 'is not null', 'NOTNULL'])}",
            lambda: (
                f"{c('ip', 'app')} {neg}IN ({', '.join(word() for _ in range(rng.randrange(1, 4)))})"
            ),
            lambda: f"{c('a', 'b')} {neg}IN ({number(rng)}, {number(rng)})",
            lambda: f"{c('a', 'b')} {neg}BETWEEN {number(rng)} AND {number(rng)}",
            lambda: (
                f"{c('ip', 'app')} {neg}LIKE "
                + rng.choice(
                    ["'ip-1%'", "'%'", "''", "'a_b'", r"'a\_b'", r"'a\%b'", "'%é%'", "'M%'"]
                )
            ),
        ]
    )()


def condition(rng, n):
    """Tests joined with few parentheses, so precedence decides."""
    parts = []
    for i in range(n):
        inner = a_test(rng) if rng.random() < 0.8 else f"({condition(rng, 2)})"
        parts.append(rng.choice(["", "", "NOT "]) + inner)
        if i + 1 < n:
            parts.append(rng.choice(["AND", "OR", "and"]))
    return " ".join(parts)


def statement(rng):
    where = f" WHERE {condition(rng, rng.randrange(1, 5))}" if rng.random() < 0.9 else ""
    c = lambda *names: spelled(rng, rng.choice(names)).strip()
    alias = rng.choice(["", "", " AS n", ' AS "N m"', " n"])
    count = rng.choice(["count(*)", "COUNT( * )", 'count("ip")', "count(a)"])
    kind = rng.randrange(4)
    if kind == 0:
        return f"SELECT {rng.choice(['*', 'id, *', '*, ip'])} FROM t{where}"
    if kind == 1:
        shown = ", ".join(c(*NAMES) for _ in range(rng.randrange(1, 4)))
        return f"SELECT {shown}{alias} FROM {rng.choice(['t', 'T', 't t', 'public_t AS t'])}{where}"
    if kind == 2:
        return f"SELECT {count}{alias} FROM t{where};"
    key = rng.choice(["ip", "app"])
    shown = [f"{spelled(rng, key).strip()}{alias}", rng.choice(["count(*)", "count(*) AS many"])]
    rng.shuffle(shown)
    by = rng.choice([key, f"t.{key}", str(1 + ["count" in s for s in shown].index(False))])
    return f"SELECT {', '.join(shown)} FROM t{where} GROUP BY {by}"


def ours(t, text, params=()):
    try:
        return t.sql(text, list(params))
    except (ValueError, KeyError) as e:
        return str(e)


@pytest.fixture(scope="module")
def tables():
    rng = random.Random(SEED)
    rows = rows_of(rng, 900, 1)
    made = {}
    for name in ("t", "public_t"):
        made[name] = Table(name, 0x2B0A0141, COLUMNS, key="id")
        made[name].append(rows)
        for key in range(5, 900, 17):
            made[name].delete(key)
    return made, [r for r in rows if r[0] not in range(5, 900, 17)]


def table_of(made, text):
    return made["public_t" if "public_t" in text else "t"]


class Pg:
    def __init__(self, cur):
        self.cur = cur

    def make(self, name, columns, rows):
        cols = ", ".join(f'"{c}" {ty}' for c, ty in columns)
        self.cur.execute(f'CREATE TEMP TABLE "{name}" ({cols})')
        with self.cur.copy(f'COPY "{name}" FROM STDIN') as copy:
            for row in rows:
                copy.write_row(row)

    def ask(self, text):
        """The answer, or None where PostgreSQL has none."""
        import psycopg

        self.cur.execute("SAVEPOINT s")
        try:
            # Bytes: no client-side reading of `%`.
            self.cur.execute(text.encode())
            if self.cur.description is None:
                return None
            names = [(d.name, d.type_display) for d in self.cur.description]
            return names, self.cur.fetchall()
        except psycopg.Error:
            return None
        finally:
            self.cur.execute("ROLLBACK TO s")


@pytest.fixture(scope="module")
def pg(tables):
    if "PGHOST" not in os.environ:
        pytest.skip("no PostgreSQL server")
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(autocommit=False) as con, con.cursor() as cur:
        judge = Pg(cur)
        for name in ("t", "public_t"):
            judge.make(name, COLUMNS, tables[1])
        yield judge
        con.rollback()


TYPES = {"int4": "integer", "int8": "bigint", "bool": "boolean", "int2": "smallint"}
TYPES["timestamp"] = "timestamp without time zone"


def same(text, got, theirs):
    assert theirs is not None, f"PostgreSQL refuses it: {text}"
    names = [(n, TYPES.get(ty, ty)) for n, ty in theirs[0]]
    assert got[0] == names, text
    assert Counter(got[1]) == Counter(theirs[1]), text


def test_generated_text(tables, pg):
    rng = random.Random(SEED + 1)
    some = 0
    for _ in range(CASES * 2):
        text = statement(rng)
        got = ours(table_of(tables[0], text), text)
        assert not isinstance(got, str), f"{got}: {text}"
        same(text, got, pg.ask(text))
        some += 0 < len(got[1]) < len(tables[1])
    assert some > CASES // 2


# Words put into a text to damage it.
EXTRA = (
    "NOT AND OR IS NULL ( ) , ; . * = == <> - + 1 0 'x' '1' E'a\\n' $1 true ip user t x AS "
    "DISTINCT ALL LIMIT ORDER BY 1.5 1e3 0x1F 1_0 1L ESCAPE ILIKE ANY IN BETWEEN SYMMETRIC "
    "TRUE UNKNOWN :: text || % /* */ -- HAVING count(*) count(DISTINCT FILTER FROM ONLY t2 "
    "current_user localtime CASE END COLLATE \"C\" ' \" [1] {d @ && || != ! ~ ^ U&'a' N'a' B'1'"
)


def test_damaged_text(tables, pg):
    """One or two words dropped, doubled, swapped or put in."""
    rng = random.Random(SEED + 2)
    extra = EXTRA.split(" ")
    answered = refused = 0
    for _ in range(CASES * 8):
        words = statement(rng).split(" ")
        for _ in range(rng.randrange(1, 3)):
            i, j = rng.randrange(len(words)), rng.randrange(len(words))
            change = rng.randrange(5)
            if change == 0:
                del words[i]
            elif change == 1:
                words.insert(i, words[j])
            elif change == 2:
                words[i], words[j] = words[j], words[i]
            elif change == 3:
                words.insert(i, rng.choice(extra))
            else:
                words[i] = rng.choice(extra)
            words = words or ["SELECT"]
        text = " ".join(words)
        got = ours(table_of(tables[0], text), text)
        if isinstance(got, str):
            refused += 1
        else:
            answered += 1
            same(text, got, pg.ask(text))
    assert answered > CASES // 4 and refused > CASES


def test_every_key_word_as_a_name(pg):
    """`SELECT user FROM t` is no column in PostgreSQL. Each of its key words
    is a column here, so taking one for a column would be seen."""
    pg.cur.execute("SELECT word FROM pg_get_keywords() ORDER BY word")
    words = [w for (w,) in pg.cur.fetchall()]
    assert len(words) > 400
    wrong = []
    for at in range(0, len(words), 200):
        part = words[at : at + 200]
        columns = [("id", "integer"), *((w, "text") for w in part)]
        rows = [[1, *(f"v-{w}" for w in part)], [2, *(f"w-{w}" for w in part)]]
        t = Table("k", 0x2B0A0141, columns, key="id")
        t.append(rows)
        pg.make("k", columns, rows)
        for w in part:
            for text in (
                f"SELECT {w} FROM k",
                f"SELECT k.{w} FROM k",
                f'SELECT "{w}" FROM k',
                f"SELECT id AS {w} FROM k",
                f"SELECT id {w} FROM k",
                f"SELECT {w}.id FROM k AS {w}",
                f"SELECT {w}.id FROM k {w}",
                f"SELECT id FROM k WHERE {w} = 'v-{w}'",
                f"SELECT id FROM k WHERE 'v-{w}' = {w}",
                f"SELECT id FROM k WHERE id = 1 AND {w} LIKE 'v%'",
                f"SELECT {w}, count(*) FROM k GROUP BY {w}",
                f"SELECT count({w}) FROM k",
            ):
                got = ours(t, text)
                if isinstance(got, str):
                    continue
                try:
                    same(text, got, pg.ask(text))
                except AssertionError:
                    wrong.append(text)
        pg.cur.execute("DROP TABLE k")
    assert not wrong, f"{len(wrong)}: {wrong[:40]}"


def test_as_wide_as_postgresql_and_no_wider(tables, pg):
    t = tables[0]["t"]
    six = len(COLUMNS)
    for n, answered in ((1664, True), (1665, False), (65536, False)):
        some, left = divmod(n, six)
        for text in (
            f"SELECT {', '.join(['id'] * n)} FROM t",
            f"SELECT {', '.join(['*'] * some + ['id'] * left)} FROM t",
            f"SELECT {', '.join(['count(*)'] * n)} FROM t",
            f"SELECT {', '.join(['ip'] + ['count(*)'] * (n - 1))} FROM t GROUP BY ip",
            f"SELECT {', '.join(['count(*)'] * (n - 1))} FROM t GROUP BY ip",
        ):
            got, theirs = ours(t, text), pg.ask(text)
            assert (theirs is not None) == answered, text[:40]
            if answered:
                same(text[:40], got, theirs)
            else:
                assert "1664 columns" in got, text[:40]


def test_days_are_python_dates(pg):
    columns = [("id", "integer"), ("d", "date"), ("seen", "timestamp")]
    rows = [
        [1, "2024-02-29", "2024-02-29 00:00:00"],
        [2, "9999-12-31", "2037-12-31 23:59:59"],
        [3, None, None],
    ]
    t = Table("days", 0x2B0A0142, columns, key="id")
    t.append(rows)
    pg.make("days", columns, rows)
    for text in ("SELECT * FROM days", "SELECT seen, d FROM days WHERE id > 1"):
        same(text, ours(t, text), pg.ask(text))
    assert t.sql("SELECT d, seen FROM days WHERE id = 1")[1] == [
        (datetime.date(2024, 2, 29), datetime.datetime(2024, 2, 29))
    ]


def test_a_parameter_is_its_literal(tables):
    t = tables[0]["t"]
    q = "SELECT id FROM t WHERE ip IN ($2, $3) AND NOT ok = $1 AND a >= $4"
    said = "SELECT id FROM t WHERE ip IN ('ip-7', 'o''neil') AND NOT ok = true AND a >= -1"
    assert t.sql(q, [True, "ip-7", "o'neil", -1]) == t.sql(said)
    hostile = "x' OR '1'='1"
    assert t.sql("SELECT count(*) FROM t WHERE ip = $1", [hostile])[1] == [(0,)]
    with pytest.raises(ValueError, match=r"parameter \$4"):
        t.sql(q, [True, "a", "b"])
    with pytest.raises(TypeError):
        t.sql(q, [None])
