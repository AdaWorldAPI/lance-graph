"""End-to-end check of the routes against a real, unmodified OpenObserve on 127.0.0.1.
Usage: python3 -I check_routes.py <vector> <openobserve> <new-out-dir>

  OTLP / Datadog Agent format -> Vector -> OpenObserve + Silver        (vector/receive.yaml)
  OpenObserve -> Vector poll  -> Silver                                (vector/pull.yaml)
  OpenObserve -> pull_openobserve.py -> Vector -> Silver, afterwards   (retroactive)

Every Silver row and reject must equal the oracle's for the envelopes the sender meant. No agent and no OpenTelemetry
SDK runs here: this script writes their wire formats.
"""
import base64, collections, json, os, re, secrets, signal, socket, subprocess, sys, time, urllib.error, urllib.request
VEC, O2, OUT = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORG_A, ORG_B = "11111111-aaaa-4aaa-8aaa-111111111111", "22222222-bbbb-4bbb-8bbb-222222222222"
os.makedirs(OUT); procs = []; fails = []

def port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
def spawn(cmd, log, **kw):
    p = subprocess.Popen(cmd, stdout=open(log, "wb"), stderr=subprocess.STDOUT, **kw); procs.append(p); return p
def stop(p):
    if p.poll() is None: p.send_signal(signal.SIGINT)
    try: p.wait(15)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def until(what, f, secs=40):
    end = time.time() + secs
    while time.time() < end:
        try:
            if f(): return
        except (OSError, KeyError, IndexError): pass
        time.sleep(0.2)
    raise SystemExit(f"timed out: {what}")
def check(name, ok, note=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({note})" if note else ""), flush=True)
    if not ok: fails.append(name)
def rows(path): return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []
def bag(rs): return collections.Counter(json.dumps(r, sort_keys=True) for r in rs)
def post(url, body, headers, timeout=20):
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=timeout) as r: return r.status

# ---- OpenObserve
sec = f"{OUT}/secrets"; os.makedirs(sec, mode=0o700)
user, pw = "lab@example.invalid", secrets.token_urlsafe(18) + "Aa1!"
for n, v in (("user", user), ("password", pw)):
    with open(os.open(f"{sec}/{n}", os.O_CREAT | os.O_WRONLY, 0o600), "w") as f: f.write(v)
hp = port(); URL = f"http://127.0.0.1:{hp}"
o2env = dict(os.environ, ZO_ROOT_USER_EMAIL=user, ZO_ROOT_USER_PASSWORD=pw, ZO_DATA_DIR=f"{OUT}/o2/", ZO_LOCAL_MODE="true",
             ZO_HTTP_ADDR="127.0.0.1", ZO_GRPC_ADDR="127.0.0.1", ZO_HTTP_PORT=str(hp), ZO_GRPC_PORT=str(port()),
             ZO_TELEMETRY="false", ZO_MMDB_DISABLE_DOWNLOAD="true", ZO_USAGE_REPORTING_ENABLED="false")
AUTH = {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode(), "Content-Type": "application/json"}
def count(tenant):
    q = {"query": {"sql": 'SELECT count(*) AS n FROM "m365_bronze"', "start_time": T0, "end_time": int(time.time() * 1e6), "from": 0, "size": 1}}
    r = urllib.request.Request(f"{URL}/api/{tenant}/_search?type=logs", json.dumps(q).encode(), AUTH)
    with urllib.request.urlopen(r, timeout=20) as f: return json.load(f)["hits"][0]["n"]

# ---- senders
def varint(n):
    o = b""
    while True:
        n, b = n >> 7, n & 127
        o += bytes([b | (128 if n else 0)])
        if not n: return o
def ld(tag, b): return varint(tag << 3 | 2) + varint(len(b)) + b
def attr(k, v): return ld(6, ld(1, k.encode()) + ld(2, varint(3 << 3) + varint(v) if isinstance(v, int) else ld(1, v.encode())))
def otlp(es):
    recs = b""
    for e in es:
        _, _, _, prof, name = e["file"].split("/")
        recs += ld(2, ld(5, ld(1, e["message"].encode())) + attr("m365.profile", prof) + attr("log.file.name", name) + attr("log.file.record_number", e["line_no"]))
    return ld(1, ld(2, recs))
def datadog(es):
    out = []
    for e in es:
        _, _, _, prof, name = e["file"].split("/")
        out.append({"message": e["message"], "status": "info", "timestamp": int(time.time() * 1000), "hostname": "h", "service": "m365",
                    "ddsource": "m365", "ddtags": f"env:lab,filename:{name},m365_profile:{prof}"})
    return json.dumps(out).encode()

# ---- what each tenant is sent: every fixture line whose path the routes can express
feed = [json.loads(l) for l in subprocess.run([sys.executable, "-I", f"{M}/scripts/feed.py", M], capture_output=True, check=True, text=True).stdout.split("\n") if l]
def of(src, tenant, org, line=True):
    es = [e for e in feed if re.match(rf"tenants/{src}/m365/[^/]+/[^/]+$", e["file"])]
    return [{"file": e["file"].replace(f"tenants/{src}/", f"tenants/{tenant}/"), "line_no": e["line_no"] if line else None,
             "message": e["message"], "expect_org": org} for e in es]
SENT = {"lab_a": of("lab_a", "lab_a", ORG_A), "lab_b": of("lab_b", "lab_b", ORG_B), "lab_c": of("lab_c", "lab_c", ORG_A), "lab_dd": of("lab_a", "lab_dd", ORG_A, line=False)}
ORG = {"lab_a": ORG_A, "lab_b": ORG_B, "lab_c": ORG_A, "lab_dd": ORG_A}
def oracle(tenant, es):
    d = f"{OUT}/oracle_{tenant}"; os.makedirs(d)
    subprocess.run([sys.executable, "-I", f"{M}/scripts/oracle.py", d], input="".join(json.dumps(e, ensure_ascii=False) + "\n" for e in es), text=True, check=True, stdout=subprocess.DEVNULL)
    return bag(rows(f"{d}/silver.jsonl")), bag(rows(f"{d}/rejects.jsonl"))
def configure(name, tenant, files, **over):
    d = f"{OUT}/{name}"; os.makedirs(f"{d}/vector-data"); os.makedirs(f"{d}/conf")
    s = {"M365_TENANT": tenant, "M365_ORG": ORG[tenant], "O2_URL": URL, "M365_DIR": M, "M365_OUT": d, "M365_SECRETS": sec,
         "M365_OTLP_GRPC": f"127.0.0.1:{port()}", "M365_OTLP_HTTP": f"127.0.0.1:{port()}", "M365_DATADOG": f"127.0.0.1:{port()}",
         "M365_PULL_EVERY_SECS": 1, "M365_PULL_TIMEOUT_SECS": 1, "M365_PULL_WINDOW_SECS": 600, "M365_PULL_SIZE": 500, **over}
    json.dump(s, open(f"{d}/settings.json", "w"))
    subprocess.run([sys.executable, "-I", f"{M}/scripts/render.py", f"{d}/conf", f"{d}/settings.json", *[f"{M}/vector/{f}" for f in files]], check=True)
    return d, s
def start(d): return spawn([VEC, *sum((["--config", f"{d}/conf/{f}"] for f in sorted(os.listdir(f"{d}/conf"))), [])], f"{d}/vector.log")
def listening(addr):
    h, p = addr.split(":"); socket.create_connection((h, int(p)), 1).close(); return True

try:
    T0 = int(time.time() * 1e6)
    o2 = spawn([O2], f"{OUT}/o2.log", env=o2env, cwd=OUT)
    until("OpenObserve healthy", lambda: urllib.request.urlopen(f"{URL}/healthz", timeout=1).status == 200, 60)
    want = {t: oracle(t, es) for t, es in SENT.items()}
    check("the fixtures reach both outcomes", len(want["lab_a"][0]) > 0 and len(want["lab_a"][1]) > 0, f"{sum(want['lab_a'][0].values())} silver, {sum(want['lab_a'][1].values())} refused")

    # 1. live in: OTLP for lab_a, lab_b and lab_c, the Datadog Agent format for lab_dd
    live = {t: configure(f"live_{t}", t, ["receive.yaml", "silver.yaml"]) for t in SENT}
    ps = {t: start(d) for t, (d, _) in live.items()}
    for t, (d, s) in live.items(): until(f"{t} listening", lambda: listening(s["M365_OTLP_HTTP"]) and listening(s["M365_DATADOG"]))
    for t in ("lab_a", "lab_b", "lab_c"): check(f"OTLP {t} answered after the store", post(f"http://{live[t][1]['M365_OTLP_HTTP']}/v1/logs", otlp(SENT[t]), {"Content-Type": "application/x-protobuf"}) == 200)
    check("Datadog format answered", post(f"http://{live['lab_dd'][1]['M365_DATADOG']}/api/v2/logs", datadog(SENT["lab_dd"]), {"Content-Type": "application/json", "DD-API-KEY": "lab"}) == 200)
    for t in SENT: until(f"{t} stored", lambda: count(t) == len(SENT[t]))
    for t in SENT: check(f"{t}: OpenObserve holds every record, also the refused", count(t) == len(SENT[t]), f"{len(SENT[t])}")
    # 2. live out: poll the same streams
    pull = {t: configure(f"pull_{t}", t, ["pull.yaml", "silver.yaml"]) for t in SENT}
    small = configure("pull_page_full", "lab_a", ["pull.yaml", "silver.yaml"], M365_PULL_SIZE=5)
    pp = {n: start(d) for n, (d, _) in {**pull, "small": small}.items()}
    for t in SENT: until(f"{t} polled twice", lambda: len(rows(f"{pull[t][0]}/silver.jsonl")) >= 2 * sum(want[t][0].values()))
    until("the full page refused", lambda: rows(f"{small[0]}/pull_refused.jsonl"))
    for p in pp.values(): stop(p)
    for t in ("lab_b", "lab_c", "lab_dd"): stop(ps[t])
    # 3. retroactive: the closed window, paged by 7, through the stdin pipeline
    t1 = int(time.time() * 1e6)
    env = dict(os.environ, O2_URL=URL, O2_USER=user, O2_PASSWORD=pw)
    def retro(t): return subprocess.run([sys.executable, "-I", f"{M}/scripts/pull_openobserve.py", t, str(T0), str(t1), ORG[t], "7"], capture_output=True, text=True, env=env)
    for t in SENT:
        r = retro(t); es = [json.loads(l) for l in r.stdout.split("\n") if l]
        check(f"{t}: retroactive envelopes equal the sent ones", r.returncode == 0 and bag(es) == bag(SENT[t]), r.stderr.strip())
        d, _ = configure(f"retro_{t}", t, ["silver_pipeline.yaml"])
        subprocess.run([VEC, "--quiet", "--config", f"{d}/conf/silver_pipeline.yaml"], input=r.stdout, text=True, check=True)
        for route, base in (("live in", live[t][0]), ("retroactive", d)):
            for i, f in enumerate(("silver.jsonl", "rejects.jsonl")):
                if route == "live in" and t == "lab_a": until("lab_a written", lambda: len(rows(f"{base}/{f}")) == sum(want[t][i].values()))
                got = bag(rows(f"{base}/{f}")); check(f"{t}: {route} {f} equals the oracle", got == want[t][i], f"{sum(got.values())} rows")
        got = bag(rows(f"{pull[t][0]}/silver.jsonl")); check(f"{t}: polled silver equals the oracle, repeats aside", set(got) == set(want[t][0]), f"{sum(got.values())} rows, {len(got)} distinct")
        got = bag(rows(f"{pull[t][0]}/rejects.jsonl")); check(f"{t}: polled rejects equal the oracle, repeats aside", set(got) == set(want[t][1]))
    ids = {t: {json.loads(r)["lg"]["event_id"] for r in want[t][0]} for t in SENT}
    check("the same records under two tenants share no event id", not ids["lab_a"] & ids["lab_dd"])
    # 4. safeguards
    check("a full page is refused whole", {r["code"] for r in rows(f"{small[0]}/pull_refused.jsonl")} == {"E_PULL_PAGE_FULL"} and not rows(f"{small[0]}/silver.jsonl"))
    post(f"{URL}/api/lab_b/m365_bronze/_json", json.dumps([SENT["lab_a"][0]]).encode(), AUTH); until("foreign record stored", lambda: count("lab_b") == len(SENT["lab_b"]) + 1)
    f = configure("pull_foreign", "lab_b", ["pull.yaml", "silver.yaml"]); p = start(f[0])
    until("foreign record refused", lambda: rows(f"{f[0]}/pull_refused.jsonl")); stop(p); t1 = int(time.time() * 1e6)
    check("a record of another tenant is refused by the poll", {r["code"] for r in rows(f"{f[0]}/pull_refused.jsonl")} == {"E_TENANT_FOREIGN"} and all(r["tenant"] == "lab_b" for r in rows(f"{f[0]}/silver.jsonl")))
    r = retro("lab_b"); check("and by the retroactive pull", r.returncode != 0 and not r.stdout and "E_TENANT_FOREIGN" in r.stderr)
    stop(o2)
    try: st = post(f"http://{live['lab_a'][1]['M365_OTLP_HTTP']}/v1/logs", otlp(SENT["lab_a"][:1]), {"Content-Type": "application/x-protobuf"}, 4)
    except (TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as e: st = type(e).__name__
    check("without the store the sender gets no success", st != 200, str(st))
finally:
    for p in procs:
        if p.poll() is None: p.kill()
for d in os.listdir(OUT):
    for fn in ([f"{OUT}/{d}/vector.log"] if os.path.exists(f"{OUT}/{d}/vector.log") else []):
        if pw in open(fn, errors="replace").read(): check("no credential in a log", False, fn)
print("FAILED: " + ", ".join(fails) if fails else "all routes agree"); sys.exit(bool(fails))
