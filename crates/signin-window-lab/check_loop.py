"""The closed-window loop against an unmodified OpenObserve and Vector on 127.0.0.1, with synthetic sign-ins.
Usage: python3 -I check_loop.py <vector> <openobserve> <signin-window> <new-out-dir>

  sign-ins -> Vector -> m365_bronze, m365_silver, m365_rejects -> one closed hour -> signin-window -> signin_gold
                                                                     signin_gold -> dashboard and alert

The hour is the last full one. It takes one to two minutes, because OpenObserve evaluates an alert once a minute.
"""
import datetime, http.server, json, os, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request
VEC, O2, WINDOW, OUT = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]), os.path.abspath(sys.argv[4])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/../lance-graph-vector/silver/m365/scripts"); sys.dont_write_bytecode = True
from lab import Lab, datadog, listening, post, stop, until
T, ORG, MIN, HOUR = "lab_a", "11111111-aaaa-4aaa-8aaa-111111111111", 60_000_000, 3_600_000_000
START = int(time.time() * 1e6) // HOUR * HOUR - HOUR
lab = Lab(VEC, O2, OUT); check = lab.check

# ---- OpenObserve over HTTP
def call(method, path, body=None, absent=None):
    r = urllib.request.Request(f"{lab.url}/api/{path}", None if body is None else json.dumps(body).encode(), lab.auth, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as f: return json.load(f)
    except urllib.error.HTTPError as e:
        if e.code == 404 and absent is not None: return absent  # the organization exists from its first record on
        raise SystemExit(f"{method} {path}: {e.code} {e.read()[:400]}")
def streams(): return {s["name"] for s in call("GET", f"{T}/streams?type=logs", absent={"list": []})["list"]}
def sql(q, start=START, end=START + HOUR, frm=0, size=1000, cache=False):
    # Without `use_cache=false` OpenObserve may answer a past range from its result cache, as it was before the late event.
    r = call("POST", f"{T}/_search?type=logs&use_cache={str(cache).lower()}", {"query": {"sql": q, "start_time": start, "end_time": end, "from": frm, "size": size}})
    if r.get("is_partial") or r.get("function_error"): raise SystemExit(f"partial answer: {q}")
    return r["hits"]
def count(stream, start=START, end=START + HOUR): return sql(f'SELECT count(*) AS n FROM "{stream}"', start, end)[0]["n"] if stream in streams() else 0
def read(stream, order, page):
    """Every row of the hour, or none: the pages must add up to the count taken before and after."""
    want, got = count(stream), []
    while len(got) < want:
        hits = sql(f'SELECT * FROM "{stream}" ORDER BY {order}', frm=len(got), size=page)
        if not hits: break
        got += hits
    if not len(got) == want == count(stream): raise SystemExit(f"{stream}: read {len(got)} of {want} rows")
    return got
def write(stream, rows):
    r = call("POST", f"{T}/{stream}/_json", rows)
    # OpenObserve answers 200 also when it drops rows; only the body says so.
    if [(s["successful"], s["failed"]) for s in r["status"]] != [(len(rows), 0)]: raise SystemExit(f"{stream} did not take every row: {r}")
    until(f"{stream} readable", lambda: count(stream) >= written[stream] + len(rows)); written[stream] += len(rows)
written = {"signin_gold": 0}

# ---- the loop: read the hour, count it in lance-graph, write what changed
def run_hour():
    hour = {"tenant": T, "start_us": START, "silver": read("m365_silver", "_timestamp, lg_event_id", 97),
            "gold": read("signin_gold", "_timestamp, revision", 97)}
    r = subprocess.run([WINDOW], input=json.dumps(hour), capture_output=True, text=True)
    rows = [json.loads(l) for l in r.stdout.splitlines()]
    if r.returncode == 0 and rows: write("signin_gold", rows)
    return r.returncode, rows, r.stderr.strip()
def minute(us): return (us - START) // MIN
def by_minute(hits, *cols):
    at = lambda h: datetime.datetime.fromisoformat(h["w"]).replace(tzinfo=datetime.timezone.utc).timestamp()
    return {minute(round(at(h) * 1e6)): tuple(h[c] for c in cols) for h in hits}
def agree(name):
    """Gold's latest counts, OpenObserve's own SQL over Silver, and what was sent: window by window."""
    b = "histogram(_timestamp, '1 minute') AS w"
    o2 = by_minute(sql(f"SELECT {b}, count(DISTINCT lg_event_id) AS n, count(DISTINCT CASE WHEN error_code <> 0 THEN lg_event_id END) AS f "
                       "FROM \"m365_silver\" WHERE source_profile = 'entra_signin' GROUP BY w"), "n", "f")
    gold = by_minute(sql(f'SELECT {b}, max(signins) AS n, max(failures) AS f FROM "signin_gold" GROUP BY w'), "n", "f")
    want = {}
    for i, (at, code) in sent.items():
        if 0 <= at - START < HOUR: n, f = want.get(minute(at), (0, 0)); want[minute(at)] = (n + 1, f + (code != 0))
    full = lambda d: {m: d.get(m, (0, 0)) for m in range(60)}
    check(f"{name}: lance-graph equals OpenObserve's SQL in every minute", len(gold) == 60 and gold == full(o2), f"{sum(n for n, _ in gold.values())} sign-ins, {len(o2)} minutes with any")
    check(f"{name}: and equals what was sent", gold == full(want))

# ---- sign-ins, in the Datadog Agent's log format
sent, lines, delivered = {}, {}, 0
def envelope(profile, record): return {"file": f"tenants/{T}/m365/{profile}/feed.jsonl", "message": json.dumps(record, separators=(",", ":"))}
def signin(i, at, code):
    s, us = divmod(at, 1_000_000)
    when = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(s)) + (f".{us:06d}" if us else "") + "Z"
    sent[i] = (at, code); lines[i] = envelope("entra_signin", {"id": f"si-{i:05d}", "createdDateTime": when, "userPrincipalName": f"user{i % 17}@lab-a.example",
        "userId": f"00000000-0000-4000-8000-{i % 17:012d}", "ipAddress": "203.0.113.7", "isInteractive": True, "status": {"errorCode": code}})
    return lines[i]
def deliver(es, stored=None):
    """Send, then wait until Bronze holds every record and Silver and rejects hold one row for each that was stored."""
    global delivered
    before = kept(); post(f"http://{conf['M365_DATADOG']}/api/v2/logs", datadog(es), {"Content-Type": "application/json", "DD-API-KEY": "lab"}); delivered += len(es)
    until("Bronze stored", lambda: count("m365_bronze", T0, now()) == delivered)
    until("Silver stored", lambda: sum(kept()) == sum(before) + (len(es) if stored is None else stored))
def now(): return int(time.time() * 1e6)
def kept(): return count("m365_silver", START - 72 * HOUR, now()), count("m365_rejects", T0, now())

# ---- the alert's receiver
fired = []
class Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        fired.append(self.rfile.read(int(self.headers["Content-Length"])).decode()); self.send_response(200); self.end_headers()
    def log_message(self, *_): pass
hook = http.server.HTTPServer(("127.0.0.1", 0), Hook); threading.Thread(target=hook.serve_forever, daemon=True).start()
def load(name): return json.load(open(f"{HERE}/openobserve/{name}.json"))

try:
    T0 = now()
    lab.openobserve(ZO_INGEST_ALLOWED_UPTO="24", ZO_SSRF_ALLOW_LOOPBACK="true", ZO_ALERT_SCHEDULE_INTERVAL="2")
    d, conf = lab.configure("vector", T, ORG, ["receive.yaml", "silver.yaml", "silver_store.yaml"])
    vec = lab.vector(d); until("Vector listening", lambda: listening(conf["M365_DATADOG"]))

    # 1. the hour as it was when it closed
    first = [signin(i, START + (i * i % 53) * MIN + i * 190_000, 50126 if i % 4 == 0 else 0) for i in range(298)]
    first += [signin(298, START, 0), signin(299, START + HOUR - 1, 50053), signin(300, START - 1, 50126), signin(301, START + HOUR, 50126)]
    other = envelope("entra_audit", {"id": "au-1", "activityDateTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(START // 10**6 + 30)), "activityDisplayName": "Update user"})
    broken = envelope("entra_signin", {"id": "si-x", "createdDateTime": "yesterday", "status": {"errorCode": 0}})
    deliver(first + [other, broken])
    check("Silver and rejects hold every Bronze record once", kept() == (303, 1), str(kept()))
    code, rows, err = run_hour()
    check("the first run writes sixty minutes, zeros included", code == 0 and [r["revision"] for r in rows] == [1] * 60 and any(r["signins"] == 0 for r in rows), err)
    agree("first run")
    check("a second run writes nothing", run_hour()[:2] == (0, []))
    deliver(first[40:90])
    check("a repeated delivery is stored again but changes nothing", run_hour()[:2] == (0, []) and count("m365_silver") == 301 + 50)
    agree("after the repeat")

    # 2. the alert, over Gold, before there is anything to report
    call("POST", f"{T}/alerts/templates", {"name": "signin_window_lab", "type": "http", "title": "", "body": '{"alert": "{alert_name}", "stream": "{stream_name}", "rows": "{rows}"}'})
    call("POST", f"{T}/alerts/destinations", {"name": "signin_window_lab", "type": "http", "method": "post", "skip_tls_verify": False, "headers": {},
                                              "template": "signin_window_lab", "url": f"http://127.0.0.1:{hook.server_port}/"})
    call("POST", f"v2/{T}/alerts?folder=default", load("alert"))
    alert = lambda: call("GET", f"v2/{T}/alerts?folder=default")["list"][0]
    until("the alert evaluated", lambda: alert().get("last_triggered_at"), 90)
    check("the alert ran and is silent", not fired and not alert().get("last_satisfied_at"), "at most 9 failures in a minute")

    panel = load("dashboard")["tabs"][0]["panels"][0]["queries"][0]["query"]
    sql(panel, cache=True)  # someone looks at the dashboard, before the late events

    # 3. late events: event time inside the hour, delivered after it was counted
    deliver([signin(900, START + 57 * MIN + 5, 0)])
    code, rows, err = run_hour()
    check("a late event revises its own minute and no other", [(minute(r["_timestamp"]), r["revision"], r["signins"]) for r in rows] == [(57, 2, 1)], err or str(rows))
    agree("after the late event")
    deliver([signin(1000 + i, START + 17 * MIN + i, 50126) for i in range(12)])
    code, rows, err = run_hour()
    check("a late burst revises one minute", [(minute(r["_timestamp"]), r["revision"]) for r in rows] == [(17, 2)], err or str(rows))
    agree("after the late burst")
    until("the alert fired", lambda: fired, 90)
    burst = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime((START + 17 * MIN) // 10**6))
    check("the alert fires, for that minute alone", len(fired) == 1 and burst in fired[0] and fired[0].count("T") == 1, fired[0])

    # 4. the dashboard: stored, read back, and its query answered
    made = call("POST", f"{T}/dashboards?folder=default", load("dashboard"))["v5"]
    back = call("GET", f"{T}/dashboards/{made['dashboardId']}?folder=default")["v5"]
    q = back["tabs"][0]["panels"][0]["queries"][0]["query"]
    hits, latest = sql(q), {}
    for r in read("signin_gold", "_timestamp, revision", 97): latest[r["_timestamp"]] = (r["signins"], r["failures"])
    check("the dashboard comes back with its query", q == panel)
    check("the dashboard's query answers sixty minutes at their latest revision", [(h["y_axis_1"], h["y_axis_2"]) for h in hits] == [latest[START + m * MIN] for m in range(60)])
    behind = [m for m, (a, b) in enumerate(zip(sql(q, cache=True), hits)) if a != b]
    print(f"note with OpenObserve's result cache on, as its dashboards ask by default, the same query is behind in minutes {behind}")
    check("while Gold keeps the earlier revisions", count("signin_gold") == 62)

    # 5. what must not pass
    before = kept()
    # `deliver` returns after OpenObserve answered Bronze, Silver and rejects: all three acknowledge, and the Datadog source
    # answers its sender only then. The next record takes the same way and is the one row that may arrive.
    deliver([signin(2000, START - 48 * HOUR, 0)], stored=0)
    deliver([envelope("entra_audit", {"id": "au-2", "activityDateTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((START - 2 * HOUR) // 10**6)), "activityDisplayName": "Update user"})])
    check("a row older than ZO_INGEST_ALLOWED_UPTO is missing from Silver, and Bronze shows it", kept() == (before[0] + 1, before[1]) and count("m365_bronze", T0, now()) == delivered, "no error anywhere else")
    call("POST", f"{T}/m365_silver/_json", [read("signin_gold", "_timestamp, revision", 97)[5]]); until("the stray row stored", lambda: count("m365_silver") == 301 + 50 + 13 + 1)
    code, rows, err = run_hour()
    check("Gold in the Silver stream refuses the hour, and nothing is written", code != 0 and not rows and "Origin" in err and count("signin_gold") == 62, err)
    stop(vec)
finally: lab.close(); hook.shutdown()
lab.finish("the loop closes")
