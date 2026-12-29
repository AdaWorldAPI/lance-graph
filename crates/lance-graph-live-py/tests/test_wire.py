"""PostgreSQL's protocol: the same bytes go to a PostgreSQL server and to
`serve`, and four PostgreSQL clients ask both.

The rule is the one of `test_sql.py`. What we answer, PostgreSQL answers with
the same messages; we may refuse more, and say so with SQLSTATE 0A000.
LIVE_CASES and LIVE_SEED change the run.
"""

import asyncio
import os
import random
import socket
import struct
import subprocess
from collections import Counter

import pytest
from lance_graph_live import Table, serve
from test_conformance import CASES, COLUMNS, SEED, rows_of
from test_sql import NAMES, statement

TYPED = [
    ("id", "integer"),
    ("small", "smallint"),
    ("big", "bigint"),
    ("ok", "boolean"),
    ("name", "text"),
    ("short", "varchar(12)"),
    ("plain", "varchar"),
    ("day", "date"),
    ("at", "timestamp"),
    ("at0", "timestamp(0)"),
]
TYPED_ROWS = [
    [1, -5, 7, True, "a", "é", "x", "1970-01-01", "1970-01-01 00:00:00", "2038-01-19 03:14:08"],
    [2, 32767, 2147483647, False, "", "", "", "2000-01-01", "2000-01-01 00:00:00", None],
    [3, -32768, -2147483648, None, None, None, None, "2024-02-29", "1999-12-31 23:59:59", None],
    [4, None, None, True, "日本", "twelve chars", "y\n\t", None, None, "2026-12-29 17:00:00"],
]


# --- both servers ---------------------------------------------------------


@pytest.fixture(scope="module")
def servers():
    """`(connect to PostgreSQL, connect to ours)`, each giving a socket."""
    if "PGHOST" not in os.environ:
        pytest.skip("no PostgreSQL server")
    psycopg = pytest.importorskip("psycopg")
    rows = rows_of(random.Random(SEED), 300, 1)
    tables = {"t": (COLUMNS, rows), "public_t": (COLUMNS, rows), "typed": (TYPED, TYPED_ROWS)}
    ours = []
    with psycopg.connect(autocommit=True) as con:
        for name, (columns, rows) in tables.items():
            made = Table(name, 0x2B0A0141, columns, key="id")
            made.append(rows)
            made.delete(2)
            ours.append(made)
            cols = ", ".join(f'"{c}" {ty}' for c, ty in columns)
            con.execute(f"CREATE TABLE {name} ({cols})")
            with con.cursor().copy(f"COPY {name} FROM STDIN") as copy:
                for row in rows:
                    copy.write_row(row)
            con.execute(f"DELETE FROM {name} WHERE id = 2")
        with serve(ours) as server:
            yield (
                f"{os.environ['PGHOST']}/.s.PGSQL.{os.environ.get('PGPORT', '5432')}",
                server.port,
            )
        for name in tables:
            con.execute(f"DROP TABLE {name}")


def dial(to):
    s = socket.socket(socket.AF_UNIX if isinstance(to, str) else socket.AF_INET)
    s.settimeout(20)
    s.connect(to if isinstance(to, str) else ("127.0.0.1", to))
    return s


# --- the protocol ---------------------------------------------------------


def z(text):
    return text.encode() + b"\0"


def message(kind, body=b""):
    return kind + struct.pack("!I", len(body) + 4) + body


def shorts(values):
    return struct.pack(f"!{len(values) + 1}H", len(values), *values)


def startup(**given):
    given = {"user": os.environ.get("PGUSER", "me"), "database": "postgres", **given}
    body = struct.pack("!I", 3 << 16) + b"".join(z(k) + z(v) for k, v in given.items()) + b"\0"
    return struct.pack("!I", len(body) + 4) + body


def query(text):
    return message(b"Q", z(text))


def parse(name, text, types=()):
    return message(
        b"P",
        z(name) + z(text) + struct.pack(f"!H{len(types)}I", len(types), *types),
    )


def bind(portal, name, values, given=(), wanted=()):
    body = z(portal) + z(name) + shorts(given) + struct.pack("!H", len(values))
    for v in values:
        body += struct.pack("!i", -1) if v is None else struct.pack("!I", len(v)) + v
    return message(b"B", body + shorts(wanted))


def describe(kind, name):
    return message(b"D", kind + z(name))


def execute(portal, most=0):
    return message(b"E", z(portal) + struct.pack("!i", most))


def close(kind, name):
    return message(b"C", kind + z(name))


SYNC, FLUSH = message(b"S"), message(b"H")


class Line:
    def __init__(self, to, first=None):
        self.sock = dial(to)
        self.file = self.sock.makefile("rb")
        self.sock.sendall(first or startup())
        self.hello = self.until()

    def until(self, last=b"Z"):
        """Messages up to `last`, or to the end of the line."""
        got = []
        while head := self.file.read(5):
            kind, size = head[:1], struct.unpack("!I", head[1:])[0]
            got.append((kind, self.file.read(size - 4)))
            if kind == last:
                break
        return got

    def ask(self, data):
        self.sock.sendall(data)
        return self.until()

    def close(self):
        self.file.close()
        self.sock.close()


def code(body):
    return next(f[1:].decode() for f in body.split(b"\0") if f[:1] == b"C")


def seen(messages):
    """What a client can tell apart, without texts and catalog numbers."""
    out = []
    for kind, body in messages:
        if kind == b"N" and code(body) == "01000":
            continue  # PostgreSQL about its own snapshots, not to the client
        if kind in b"EN":
            out.append((kind, code(body)))
        elif kind == b"T":
            (n,), rest, columns = struct.unpack("!H", body[:2]), body[2:], []
            for _ in range(n):
                name, rest = rest.split(b"\0", 1)
                columns.append((name, rest[6:18]))
                rest = rest[18:]
            out.append((kind, columns))
        else:
            out.append((kind, body))
    return out


def unordered(messages):
    """Runs of rows sorted: neither server promises an order."""
    out, rows = [], []
    for m in [*messages, (b"", b"")]:
        if m[0] == b"D":
            rows.append(m)
            continue
        out += sorted(rows) + [m]
        rows = []
    return out


def counted(messages):
    """Rows without their content: which groups are on a page is open."""
    return [(k, b"" if k == b"D" else what) for k, what in messages]


def refused(messages):
    return any(kind == b"E" and what == "0A000" for kind, what in messages)


# --- generated sequences --------------------------------------------------

ASKED = [
    ("SELECT id, a FROM t WHERE a > $1", [23]),
    ("SELECT ip, count(*) FROM t WHERE a > $1 AND ok = $2 GROUP BY ip", [23, 16]),
    ("SELECT count(*) FROM t WHERE ip = $2 OR ip LIKE $1", [25, 25]),
    ("SELECT * FROM t WHERE id IN ($1, $2, $1)", [23, 23]),
    ("SELECT * FROM typed", []),
    ("SELECT id FROM typed WHERE short = $1 OR plain = $1 OR name = $1", [25]),
    ("SELECT small, big FROM typed WHERE small < $1 AND big >= $2", [21, 20]),
    ("SELECT id FROM typed WHERE ok = $1", [16]),
    ("SELECT id FROM typed WHERE small IN ($1, $2) OR big IN ($2, small, $3)", [21, 21, 20]),
    ("SELECT id FROM typed WHERE small IN ($1, 5) AND id IN ($2, 5)", [23, 23]),
    ("SELECT id FROM typed WHERE short IN ($1, $2) OR plain IN ($3)", [1043, 1043, 25]),
    ("SELECT id FROM typed WHERE short IN ($1, 'x') OR name IN ($1, $2)", [1043, 25]),
    ("SELECT id FROM typed WHERE small = $1 OR id = $1 OR ok IN ($2, true)", [21, 16]),
    ("SELECT id FROM t WHERE a = $2", [0, 23]),
    ("SELECT id FROM t WHERE a = $1 AND ip = $1", [23]),
    ("SELECT nope FROM t", []),
    ("SELECT id FROM t WHERE nope = $1", [23]),
    ("SELECT id FROM nope", []),
    ("SELEC id FROM t", []),
    ("", []),
    (" ; ", []),
]
STEPS = ["BEGIN", "begin;", "START TRANSACTION", "COMMIT", "END", "ROLLBACK", "abort work"]
STEPS += ["DEALLOCATE s1", 'deallocate prepare "s2"', "DEALLOCATE ALL"]
NUMBERS = {21: "!h", 23: "!i", 20: "!q"}


def value(rng, oid, binary):
    """A parameter of this type as bytes, now and then a wrong one."""
    if rng.random() < 0.02:
        return rng.choice([b"", b"zz", b"\xff\xfe", b"99999999999", b"1\x00", b"\0\0\0"])
    if oid in NUMBERS:
        n = rng.choice([-1, 0, 1, 2, 7, 150])
        spelled = rng.choice([str(n), f" {n} ", f"{n:+03d}\n"])
        return struct.pack(NUMBERS[oid], n) if binary else spelled.encode()
    if oid == 16:
        b = rng.randrange(2)
        if binary:
            return bytes([b])
        return rng.choice([[b"f", b"FALSE", b"of", b" 0", b"no"], [b"t", b"tru", b"ON", b"1 "]][b])
    return rng.choice(["ip-1", "ip-2%", "é", "", "Müller", "x", "%"]).encode()


def flow(rng, known):
    """What a client sends for one prepared query, nothing wrong in it but
    now and then a value."""
    name, portal = rng.choice(["", "s1", "s2"]), rng.choice(["", "p1", "p2"])
    text, types = rng.choice([*ASKED[:12], (statement(rng), []), (rng.choice(STEPS), [])])
    known[name] = types
    data = close(b"S", name) + close(b"P", portal)
    data += parse(name, text, rng.choice([[], types]))
    data += describe(b"S", name) * rng.randrange(2)
    given = [rng.randrange(2) for _ in types]
    values = [value(rng, t, b) for t, b in zip(types, given)]
    data += bind(portal, name, values, given, rng.choice([[], [0], [1]]))
    data += describe(b"P", portal) * rng.randrange(2)
    for most in rng.choice([[0], [0], [2, 0], [1, 1, 1000], [3]]):
        data += execute(portal, most)
    return data, [portal]


def sequence(rng, known, failed):
    """Messages up to one Sync or Query. `known` is what the names stand for,
    as far as a client can guess. In a `failed` transaction no portal of
    before is used: PostgreSQL 16.15 can crash on that."""
    if rng.random() < 0.25:
        return query(rng.choice([statement(rng), rng.choice(STEPS), rng.choice(ASKED)[0]]))
    data, bound = b"", []
    if not failed and rng.random() < 0.7:
        data, bound = flow(rng, known)
    for _ in range(rng.randrange(1, 7) if not data else rng.randrange(4)):
        name, portal = rng.choice(["", "", "s1", "s2"]), rng.choice(["", "", "p1", "p2"])
        kind = rng.randrange(7 if failed else 12)
        # Mostly names that stand for something.
        if kind >= 3 and known and rng.random() < 0.95:
            name = rng.choice(list(known))
        if kind >= 7 and bound and rng.random() < 0.9:
            portal = rng.choice(bound)
        if kind < 3:
            if name in known and rng.random() < 0.9:
                data += close(b"S", name)
            text, types = rng.choice(
                [*ASKED, *[(s, []) for s in rng.sample(STEPS, 3)], (statement(rng), [])]
            )
            stated = [rng.choice([0, 0, t, t, 705, 25, 20, 16]) for t in types]
            stated = stated[: rng.randrange(len(types) + 1)]
            if rng.random() < 0.03:
                stated = [*types, rng.choice([0, 23])]
            data += parse(name, text, stated)
            known[name] = [s if s not in (0, 705) else t for s, t in zip(stated, types)]
            known[name] += types[len(stated) :]
        elif kind < 7:
            types = known.get(name, [])
            given = [rng.randrange(2) for _ in types]
            values = [value(rng, t, b) for t, b in zip(types, given)]
            if len(set(given)) == 1 and rng.random() < 0.5:
                given = given[:1]
            elif not any(given):
                given = []
            if rng.random() < 0.03:
                values.append(b"1")
            wanted = rng.choice([[], [], [], [1], [1], [1], [0], [0, 1], [0] * 10])
            data += bind(portal, name, values, given, wanted)
            bound.append(portal)
            if rng.random() < 0.8:
                data += execute(portal, rng.choice([0, 0, 0, 1, 3, 1000]))
        elif kind < 10:
            data += execute(portal, rng.choice([0, 0, 1, 3, 1000]))
        elif kind == 10:
            data += describe(*rng.choice([(b"S", name), (b"P", portal)]))
        else:
            data += rng.choice([close(b"S", name), close(b"P", portal), FLUSH])
    return data + SYNC


def test_generated_messages(servers):
    rng = random.Random(SEED + 3)
    met, compared, cut = Counter(), 0, 0
    lines = None
    for _ in range(CASES * 24):
        if lines is None or rng.random() < 0.05:
            for line in lines or ():
                line.close()
            lines, known, asked = [Line(to) for to in servers], {}, []
            paged = failed = False
        data = sequence(rng, known, failed)
        asked.append(data)
        theirs, ours = (seen(line.ask(data)) for line in lines)
        if refused(ours):
            # From here on the two sessions may stand elsewhere.
            assert ours[-1][0] == b"Z"
            cut, lines = cut + 1, None
            continue
        failed = ours[-1] == (b"Z", b"E")
        paged |= (b"s", b"") in ours
        if paged and any(b"GROUP BY" in a for a in asked):
            ours, theirs = counted(ours), counted(theirs)
        assert unordered(ours) == unordered(theirs), asked
        compared += 1
        met.update((k, what if k in b"EN" else b"") for k, what in ours)
    print(compared, cut, sorted(met.items()))  # with -s
    assert compared > cut
    for kind in b"12CDEINTZnst3":
        assert any(k == bytes([kind]) for k, _ in met), chr(kind)
    for sqlstate in ("25P02", "26000", "34000", "42P03", "42P05", "08P01", "22P02", "42703"):
        assert met[b"E", sqlstate], sqlstate


def test_every_type_in_both_formats(servers):
    names = [c for c, _ in TYPED]
    for text in ("SELECT * FROM typed", f"SELECT {', '.join(reversed(names))} FROM typed"):
        for wanted in ([], [1], [0, 1] * 5):
            data = parse("", text) + bind("", "", [], [], wanted)
            data += describe(b"S", "") + describe(b"P", "") + execute("") + SYNC
            theirs, ours = (seen(Line(to).ask(data)) for to in servers)
            assert ours == theirs, (text, wanted)
            assert Counter(k for k, _ in ours)[b"D"] == 3


def test_every_spelling_of_an_integer(servers):
    """Bounds, bases, underscores and spaces; and what is wrong with a text."""
    rng = random.Random(SEED + 4)
    lines = [Line(to) for to in servers]
    met = Counter()
    for _ in range(CASES * 12):
        oid = rng.choice(list(NUMBERS))
        if rng.random() < 0.5:
            bits = rng.choice([4, 8, 15, 16, 31, 32, 63, 64])
            n = 2**bits + rng.randrange(-2, 3)
            text = rng.choice(["{:d}", "{:_d}", "0x{:x}", "0X{:_X}", "0o{:o}", "0b{:b}"]).format(n)
            text = rng.choice(["", "-", "+", " -"]) + text + rng.choice(["", "", " ", "z", "_"])
        else:
            text = "".join(rng.choice("0019xXobaF__-+ \n") for _ in range(rng.randrange(1, 7)))
        data = parse("", "SELECT count(*) FROM t WHERE id < $1", [oid])
        data += bind("", "", [text.encode()]) + execute("") + SYNC
        theirs, ours = (seen(line.ask(data)) for line in lines)
        if refused(ours):
            # Read, but no value of an integer column.
            assert oid == 20 and all(k != b"E" for k, _ in theirs), (oid, text)
            continue
        assert ours == theirs, (oid, text)
        met[ours[1] if ours[1][0] == b"E" else b"2"] += 1
    for line in lines:
        line.close()
    assert len(met) == 3 and min(met.values()) > CASES // 4, met


def test_a_page_at_a_time(servers):
    data = parse("", "SELECT id FROM t WHERE id < 8") + bind("", "", [])
    data += execute("", 2) + execute("", 3) + execute("", 1) + execute("", 9) + execute("") + SYNC
    theirs, ours = (seen(Line(to).ask(data)) for to in servers)
    assert ours == theirs
    assert [k for k, _ in ours] == [bytes([k]) for k in b"12DDsDDDsDsCCZ"]


# --- clients --------------------------------------------------------------


def with_psql(port, host):
    base = ["psql", "-X", "-At", "-h", host, "-p", str(port), "postgres"]
    text = "SELECT ip, count(*) FROM t WHERE a > $1 GROUP BY ip \\bind 1 \\g\n"
    text += "BEGIN;\nSELECT * FROM typed;\nCOMMIT;\nSELECT nope FROM t;\nSELECT count(*) FROM t;\n"
    env = {**os.environ, "PGUSER": os.environ.get("PGUSER", "me")}
    out = subprocess.run(base, input=text, env=env, capture_output=True, text=True, check=True)
    return sorted(out.stdout.splitlines()), out.stderr.count("ERROR")


def with_psycopg(port, host):
    import psycopg

    got = []
    with psycopg.connect(host=host, port=port, dbname="postgres", user=os.environ["PGUSER"]) as con:
        for binary in (False, True):
            cur = con.cursor(binary=binary)
            got.append(sorted(cur.execute("SELECT * FROM typed").fetchall(), key=str))
            cur.execute("SELECT id FROM t WHERE a > %s AND ok = %s", [1, True])
            got.append(sorted(cur.fetchall()))
            got.append(cur.execute(PLAIN).fetchall())
        for n in range(8):  # prepared by name from the sixth on
            got.append(con.execute("SELECT id FROM t WHERE id = %s", [n]).fetchall())
        try:
            con.execute("SELECT nope FROM t")
        except psycopg.errors.UndefinedColumn:
            con.rollback()
        with con.pipeline():
            many = [con.execute("SELECT count(*) FROM t WHERE a > %s", [n]) for n in range(5)]
            got.append([m.fetchone() for m in many])
        got.append(con.info.transaction_status.name)
    return got


PLAIN = "SELECT count(*) FROM t WHERE ip = 'ip-1'"


def with_asyncpg(port, host):
    asyncpg = pytest.importorskip("asyncpg")

    async def run():
        user = os.environ["PGUSER"]
        con = await asyncpg.connect(host=host, port=port, user=user, database="postgres")
        rows = "SELECT * FROM typed"
        got = [sorted(map(tuple, await con.fetch(rows)), key=str), await con.fetchval(PLAIN)]
        got.append(tuple(await con.fetchrow("SELECT id, ip FROM t WHERE id = $1", 7)))
        async with con.transaction():
            got.append(await con.fetchval("SELECT count(*) FROM t WHERE ip LIKE $1", "ip-1%"))
            many = con.cursor("SELECT id FROM t WHERE a > $1", 0, prefetch=7)
            got.append(sorted([r[0] async for r in many]))
        try:
            await con.fetch("SELECT nope FROM t")
        except asyncpg.UndefinedColumnError:
            got.append("undefined")
        prepared = await con.prepare("SELECT ip, count(*) FROM t WHERE ok = $1 GROUP BY ip")
        got.append([(a.name, a.type.name) for a in prepared.get_attributes()])
        got.append(sorted(map(tuple, await prepared.fetch(True)), key=str))
        await con.close()
        return got

    return asyncio.run(run())


def with_pg8000(port, host):
    native = pytest.importorskip("pg8000.native")
    to = {"host": host} if host[0] != "/" else {"unix_sock": f"{host}/.s.PGSQL.{port}"}
    con = native.Connection(os.environ["PGUSER"], port=port, database="postgres", **to)
    got = [sorted(con.run("SELECT * FROM typed"), key=str), con.run(PLAIN)]
    got.append(sorted(con.run("SELECT id FROM t WHERE ip = :ip AND a > :a", ip="ip-1", a=0)))
    con.run("START TRANSACTION")
    got.append(con.run("SELECT count(*) FROM t WHERE ok"))
    con.run("ROLLBACK")
    con.close()
    return got


@pytest.mark.parametrize("client", [with_psql, with_psycopg, with_asyncpg, with_pg8000])
def test_clients_see_the_same(servers, client):
    from pathlib import Path

    theirs = client(int(os.environ.get("PGPORT", "5432")), str(Path(servers[0]).parent))
    assert client(servers[1], "127.0.0.1") == theirs
    assert len(str(theirs)) > 100


# --- what has no counterpart ----------------------------------------------


@pytest.fixture
def small():
    t = Table("t", 0x2B0A0141, COLUMNS, key="id")
    t.append(rows_of(random.Random(1), 20, 1))
    return t


def test_rows_of_the_next_statement(small):
    with serve([small]) as server:
        line = Line(server.port)
        count = lambda: dict(line.ask(query("SELECT count(*) FROM t")))[b"D"][6:]
        assert count() == b"20"
        small.append(rows_of(random.Random(2), 5, 100))
        small.delete(3)
        assert count() == b"24"
        lane = small.lane("id").values  # a borrowed lane stops no reader
        assert count() == b"24"
        del lane


def test_only_this_machine_and_until_stop(small):
    with pytest.raises(OSError, match="loopback"):
        serve([small], host="0.0.0.0")
    with pytest.raises(ValueError, match="twice"):
        serve([small, small])
    server = serve([small])
    line = Line(server.port)
    server.stop()
    server.stop()
    assert line.until() == []
    with pytest.raises(OSError):
        dial(server.port)


def test_names_are_columns():
    assert NAMES == [c for c, _ in COLUMNS]
