"""Splits vrl-harness results into silver.jsonl / rejects.jsonl. Usage: split_harness.py <envelopes.jsonl> <dir>"""
import json, sys
env = [json.loads(l) for l in open(sys.argv[1])]; o = sys.argv[2]
res = [json.loads(l) for l in open(o + "/results.jsonl")]
assert len(env) == len(res), (len(env), len(res))
with open(o + "/silver.jsonl", "w") as s, open(o + "/rejects.jsonl", "w") as r:
    for e, x in zip(env, res):
        if "ok" in x: s.write(json.dumps(x["ok"], sort_keys=True) + "\n")
        else:
            m = x.get("abort") or ("E_RUNTIME_ERROR: " + x.get("error", ""))
            r.write(json.dumps({"src_file": e["file"], "src_line": e["line_no"], "raw": e["message"], "reason": m, "code": m.split(":")[0]}, sort_keys=True) + "\n")
