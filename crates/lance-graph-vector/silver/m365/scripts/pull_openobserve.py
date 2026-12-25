"""Retroactive pull: the Bronze envelopes one tenant's OpenObserve stream received in [start_us, end_us) on stdout,
ready for `vector --config vector/silver_pipeline.yaml` or any runner of the Silver program.

Usage: O2_URL=.. O2_USER=.. O2_PASSWORD=.. python3 -I pull_openobserve.py <tenant> <start_us> <end_us> [org_guid] [page]

The window is receive time (`_timestamp`). It must lie in the past, so nothing can arrive in it while it is read.
Nothing is printed unless every record the store counts in the window was read: exit 3 otherwise.
"""
import base64, json, os, sys, time, urllib.request
tenant, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
org = sys.argv[4] if len(sys.argv) > 4 else ""
page = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
if end > time.time() * 1e6: sys.exit("the window ends in the future")
auth = "Basic " + base64.b64encode(f"{os.environ['O2_USER']}:{os.environ['O2_PASSWORD']}".encode()).decode()
def search(sql, frm, size):
    q = {"query": {"sql": sql, "start_time": start, "end_time": end, "from": frm, "size": size}}
    r = urllib.request.Request(f"{os.environ['O2_URL']}/api/{tenant}/_search?type=logs", json.dumps(q).encode(),
                               {"Authorization": auth, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as f: return json.load(f)["hits"]
want = search('SELECT count(*) AS n FROM "m365_bronze"', 0, 1)[0]["n"]
rows = []
# `*`, because a stream fed only by the Datadog Agent has no `line_no` column. Two rows equal in all three sort keys are
# the same provider record, so a page boundary between them loses nothing.
while len(rows) < want:
    got = search('SELECT * FROM "m365_bronze" ORDER BY _timestamp, file, message', len(rows), page)
    if not got: break
    rows += got
if len(rows) != want:
    print(f"incomplete: {len(rows)} of {want} records read", file=sys.stderr); sys.exit(3)
for h in rows:
    if not h["file"].startswith(f"tenants/{tenant}/"): sys.exit(f"E_TENANT_FOREIGN: not a record of {tenant}")
for h in rows:
    e = {"file": h["file"], "line_no": h.get("line_no"), "message": h["message"]}
    if org: e["expect_org"] = org
    print(json.dumps(e, separators=(",", ":"), ensure_ascii=False))
