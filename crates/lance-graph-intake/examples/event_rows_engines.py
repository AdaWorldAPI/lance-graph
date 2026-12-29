#!/usr/bin/env python3
"""Give the cases `event_rows_parity` wrote to other engines and time them.

    python3 event_rows_engines.py <out-dir> [path to an openobserve binary]

PostgreSQL's answers in `cases.txt` are the reference. DuckDB and DataFusion
run in this process, from memory (`pip install duckdb datafusion pyarrow`).
OpenObserve, if a binary is given, is started on a loopback port with a
throwaway data directory and stopped again. Exits 1 if DuckDB or DataFusion
differ anywhere; OpenObserve's differences are listed, not judged.

Times are medians in microseconds, answer included, HTTP excluded. The
in-memory engines run on one thread, as Quack does, over text columns and over
dictionary-coded ones, which is how Quack's lanes hold text.
"""
import base64, json, os, pathlib, secrets, socket, subprocess, sys, tempfile, time
import urllib.error, urllib.request
from collections import Counter

import datafusion, duckdb
import pyarrow as pa

OUT = pathlib.Path(sys.argv[1])
NAMES = ["id", "usr", "ip", "app", "code", "ms", "ok"]


def cells(line, kinds):
    return [None if c == "\\N" else k(c) for c, k in zip(line.split("\t"), kinds)]


def spelled(v):
    return None if v is None else ("f", "t")[v] if isinstance(v, bool) else str(v)


def bag(rows):
    return Counter(tuple(spelled(v) for v in r) for r in rows)


kinds = [int, str, str, str, int, int, lambda c: c == "t"]
s = [cells(l, kinds) for l in (OUT / "s.tsv").read_text().split("\n")[:-1]]
f = [cells(l, [str])[0] for l in (OUT / "f.tsv").read_text().split("\n")[:-1]]
types = [pa.int32(), pa.string(), pa.string(), pa.string(), pa.int32(), pa.int32(), pa.bool_()]
plain = pa.table([pa.array(c, t) for c, t in zip(zip(*s), types)], names=NAMES)
listed = pa.table([pa.array(f, pa.string())], names=["ip"])
coded = plain
for i in (1, 2, 3):
    coded = coded.set_column(i, NAMES[i], plain[i].combine_chunks().dictionary_encode())
listed_coded = pa.table([listed["ip"].combine_chunks().dictionary_encode()], names=["ip"])

cases = []
for line in (OUT / "cases.txt").read_text().split("\n")[:-1]:
    name, refused, sql, rows = line.split("\x1f")
    rows = [tuple(None if c == "\x01" else c for c in r.split("\x1d")) for r in rows.split("\x1e")[:-1]]
    cases.append((name, refused, sql, Counter(rows)))
bench = [l.split("\x1f") for l in (OUT / "bench.txt").read_text().split("\n")[:-1]]


def duck(tables, enum=False):
    con = duckdb.connect(config={"threads": 1})
    for name, t in tables.items():
        con.register("arrow_in", t)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM arrow_in")
        con.unregister("arrow_in")
    # DuckDB unpacks Arrow dictionaries on the way in; ENUM is its coded text.
    # Both `ip` columns share one type, or a join would compare them as text.
    for i, c in enumerate(["usr", "ip", "app"] if enum else []):
        con.execute(f"CREATE TYPE e{i} AS ENUM (SELECT DISTINCT {c} FROM s WHERE {c} IS NOT NULL ORDER BY {c})")
        for name in ("s", "f") if c == "ip" else ("s",):
            con.execute(f"ALTER TABLE {name} ALTER {c} TYPE e{i} USING TRY_CAST({c} AS e{i})")
    return lambda sql: con.execute(sql).fetchall()


def fusion(tables):
    ctx = datafusion.SessionContext(datafusion.SessionConfig().with_target_partitions(1))
    for name, t in tables.items():
        ctx.register_record_batches(name, [t.combine_chunks().to_batches()])

    def ask(sql):
        batches = ctx.sql(sql).collect()
        return [r for b in batches for r in zip(*(c.to_pylist() for c in b.columns))]

    return ask


def median(ask, sql):
    took, begun = [], time.perf_counter()
    while len(took) < 9 or (len(took) < 199 and time.perf_counter() - begun < 0.5):
        b = time.perf_counter_ns()
        ask(sql)
        took.append((time.perf_counter_ns() - b) / 1e3)
    return sorted(took)[len(took) // 2]


def judge(engine, ask):
    same, wrong, failed = 0, [], []
    for name, _, sql, want in cases:
        try:
            got = bag(ask(sql))
        except Exception as e:  # an engine's refusal is a result here
            failed.append((name, sql, " ".join(str(e).split())))
            continue
        if got == want:
            same += 1
        else:
            wrong.append((name, sql, f"want {(want - got).most_common(2)}, got {(got - want).most_common(2)}"))
    print(f"{engine}: {same} of {len(cases)} equal PostgreSQL, {len(wrong)} differ, {len(failed)} refused")
    for kind, some in ("DIFFERS", wrong), ("REFUSED", failed):
        for name, sql, why in some[:6]:
            print(f"  {kind} {name}: {sql[:160]}\n    {why[:260]}")
    return not wrong and not failed


class OpenObserve:
    def __init__(self, binary):
        self.dir = tempfile.TemporaryDirectory(prefix="event-rows-o2-")
        user, password = "lab@example.invalid", secrets.token_urlsafe(18) + "Aa1!"
        self.port, grpc = self.free(), self.free()
        env = dict(
            os.environ, ZO_ROOT_USER_EMAIL=user, ZO_ROOT_USER_PASSWORD=password,
            ZO_DATA_DIR=self.dir.name + "/d/", ZO_LOCAL_MODE="true", ZO_TELEMETRY="false",
            ZO_HTTP_ADDR="127.0.0.1", ZO_GRPC_ADDR="127.0.0.1", ZO_HTTP_PORT=str(self.port),
            ZO_GRPC_PORT=str(grpc), ZO_MMDB_DISABLE_DOWNLOAD="true", ZO_USAGE_REPORTING_ENABLED="false",
        )  # fmt: skip
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
        self.log = open(self.dir.name + "/log", "wb")
        self.child = subprocess.Popen([binary], cwd=self.dir.name, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        self.t0 = int(time.time() * 1e6) - 10**9

    @staticmethod
    def free():
        with socket.socket() as x:
            x.bind(("127.0.0.1", 0))
            return x.getsockname()[1]

    def call(self, path, body=None):
        body = None if body is None else json.dumps(body).encode()
        head = {"Authorization": self.auth, "Content-Type": "application/json"}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", body, head)
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code} {e.read()[:300]!r}") from None

    def search(self, sql):
        q = {"sql": sql, "start_time": self.t0 - 1, "end_time": self.t0 + 10**9, "from": 0, "size": len(s) + 1}
        r = self.call("/api/default/_search?type=logs&use_cache=false", {"query": q})
        if r.get("function_error"):
            raise RuntimeError(str(r["function_error"]))
        return r

    def load(self):
        for _ in range(300):
            try:
                self.call("/healthz")
                break
            except OSError:
                time.sleep(0.2)
        # A field without a value is left out, as a shipper would send it.
        rows = [{"_timestamp": self.t0 + r[0], **{n: v for n, v in zip(NAMES, r) if v is not None}} for r in s]
        flagged = [{"_timestamp": self.t0 + i, "nr": i, **({"ip": v} if v is not None else {})} for i, v in enumerate(f)]
        for stream, records in ("s", rows), ("f", flagged):
            for i in range(0, len(records), 5000):
                part = self.call(f"/api/default/{stream}/_json", records[i : i + 5000])["status"][0]
                assert part["failed"] == 0, part
            for _ in range(100):
                try:
                    if self.search(f"SELECT count(*) AS n FROM {stream}")["hits"][0]["n"] == len(records):
                        break
                except (RuntimeError, IndexError):
                    pass
                time.sleep(0.2)
            else:
                raise SystemExit(f"OpenObserve never showed all of {stream}")

    def ask(self, sql):
        columns = [c for c in "klnabc" if f" AS {c}" in sql]
        return [tuple(h.get(c) for c in columns) for h in self.search(sql)["hits"]]

    def stop(self):
        self.child.kill()
        self.child.wait()
        self.log.close()
        self.dir.cleanup()


print(f"DuckDB {duckdb.__version__}, DataFusion {datafusion.__version__}, {len(s)} live rows")
text, code = {"s": plain, "f": listed}, {"s": coded, "f": listed_coded}
engines = {"DuckDB": duck(text), "DataFusion": fusion(text)}
ok = all([judge(n, a) for n, a in engines.items()])
timed = {**engines, "DuckDB coded": duck(text, enum=True), "DataFusion coded": fusion(code)}
table = [[name, float(q), float(p), *(median(a, sql) for a in timed.values())] for name, sql, q, p in bench]
head = ["query", "Quack", "PostgreSQL", *timed]
if len(sys.argv) > 2:
    o2 = OpenObserve(sys.argv[2])
    try:
        o2.load()
        judge("OpenObserve", o2.ask)
        for row, (_, sql, _, _) in zip(table, bench):
            row.append(sorted(o2.search(sql)["took"] for _ in range(7))[3] * 1e3)
        head.append("OpenObserve")
    finally:
        o2.stop()
print(" | ".join(head))
for row in table:
    print(" | ".join([row[0], *(f"{v:,.1f}" if v < 100 else f"{v:,.0f}" for v in row[1:])]))
sys.exit(not ok)
