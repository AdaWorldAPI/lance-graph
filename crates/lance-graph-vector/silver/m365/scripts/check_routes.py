"""End-to-end check of the routes against a real, unmodified OpenObserve on 127.0.0.1.
Usage: python3 -I check_routes.py <vector> <openobserve> <new-out-dir>

  OTLP / Datadog Agent format -> Vector -> OpenObserve + Silver        (vector/receive.yaml)
  OpenObserve -> Vector poll  -> Silver                                (vector/pull.yaml)
  OpenObserve -> pull_openobserve.py -> Vector -> Silver, afterwards   (retroactive)

Every Silver row and reject must equal the oracle's for the envelopes the sender meant. No agent and no OpenTelemetry
SDK runs here: this script writes their wire formats.
"""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request
VEC, O2, OUT = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORG_A, ORG_B = "11111111-aaaa-4aaa-8aaa-111111111111", "22222222-bbbb-4bbb-8bbb-222222222222"
sys.path.insert(0, f"{M}/scripts"); sys.dont_write_bytecode = True
from lab import Lab, bag, datadog, listening, post, rows, stop, until
lab = Lab(VEC, O2, OUT); URL, AUTH, user, pw, check, start = lab.url, lab.auth, lab.user, lab.password, lab.check, lab.vector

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
def configure(name, tenant, files, **over): return lab.configure(name, tenant, ORG[tenant], files, **over)

try:
    T0 = int(time.time() * 1e6)
    o2 = lab.openobserve()
    want = {t: oracle(t, es) for t, es in SENT.items()}
    check("the fixtures reach both outcomes", len(want["lab_a"][0]) > 0 and len(want["lab_a"][1]) > 0, f"{sum(want['lab_a'][0].values())} silver, {sum(want['lab_a'][1].values())} refused")

    # 1. live in: OTLP for lab_a, lab_b and lab_c, the Datadog Agent format for lab_dd
    live = {t: configure(f"live_{t}", t, ["receive.yaml", "silver.yaml", "silver_files.yaml"]) for t in SENT}
    ps = {t: start(d) for t, (d, _) in live.items()}
    for t, (d, s) in live.items(): until(f"{t} listening", lambda: listening(s["M365_OTLP_HTTP"]) and listening(s["M365_DATADOG"]))
    for t in ("lab_a", "lab_b", "lab_c"): check(f"OTLP {t} answered after the store", post(f"http://{live[t][1]['M365_OTLP_HTTP']}/v1/logs", otlp(SENT[t]), {"Content-Type": "application/x-protobuf"}) == 200)
    check("Datadog format answered", post(f"http://{live['lab_dd'][1]['M365_DATADOG']}/api/v2/logs", datadog(SENT["lab_dd"]), {"Content-Type": "application/json", "DD-API-KEY": "lab"}) == 200)
    for t in SENT: until(f"{t} stored", lambda: count(t) == len(SENT[t]))
    for t in SENT: check(f"{t}: OpenObserve holds every record, also the refused", count(t) == len(SENT[t]), f"{len(SENT[t])}")
    # 2. live out: poll the same streams
    pull = {t: configure(f"pull_{t}", t, ["pull.yaml", "silver.yaml", "silver_files.yaml"]) for t in SENT}
    small = configure("pull_page_full", "lab_a", ["pull.yaml", "silver.yaml", "silver_files.yaml"], M365_PULL_SIZE=5)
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
    f = configure("pull_foreign", "lab_b", ["pull.yaml", "silver.yaml", "silver_files.yaml"]); p = start(f[0])
    until("foreign record refused", lambda: rows(f"{f[0]}/pull_refused.jsonl")); stop(p); t1 = int(time.time() * 1e6)
    check("a record of another tenant is refused by the poll", {r["code"] for r in rows(f"{f[0]}/pull_refused.jsonl")} == {"E_TENANT_FOREIGN"} and all(r["tenant"] == "lab_b" for r in rows(f"{f[0]}/silver.jsonl")))
    r = retro("lab_b"); check("and by the retroactive pull", r.returncode != 0 and not r.stdout and "E_TENANT_FOREIGN" in r.stderr)
    stop(o2)
    try: st = post(f"http://{live['lab_a'][1]['M365_OTLP_HTTP']}/v1/logs", otlp(SENT["lab_a"][:1]), {"Content-Type": "application/x-protobuf"}, 4)
    except (TimeoutError, urllib.error.URLError, urllib.error.HTTPError) as e: st = type(e).__name__
    check("without the store the sender gets no success", st != 200, str(st))
finally: lab.close()
lab.finish("all routes agree")
