"""Exact comparison of two JSONL sets keyed by (src_file, src_line). Usage: compare.py <expected.jsonl> <actual.jsonl> [ignore_field,...]"""
import json, sys
def canon(v): return json.dumps(v, sort_keys=True)  # tells 0, 0.0, false and "0" apart; `==` does not
def load(p, ign):
    out = {}
    for l in open(p):
        d = json.loads(l)
        for f in ign: d.pop(f, None)
        k = (d["src_file"], d["src_line"])
        if k in out: sys.exit(f"duplicate key {k} in {p}")
        out[k] = d
    return out
ign = [f for f in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if f]
e, a = load(sys.argv[1], ign), load(sys.argv[2], ign)
fails = 0
for k in sorted(set(e) | set(a)):
    if k not in a: print("MISSING", k); fails += 1
    elif k not in e: print("UNEXPECTED", k); fails += 1
    elif canon(e[k]) != canon(a[k]):
        fails += 1
        for f in sorted(set(e[k]) | set(a[k])):
            if canon(e[k].get(f, "<absent>")) != canon(a[k].get(f, "<absent>")):
                print("DIFF", k, f, repr(e[k].get(f, "<absent>")), "!=", repr(a[k].get(f, "<absent>")))
print(f"{sys.argv[2]}: {len(a)} rows, {len(e)} expected, {fails} mismatching")
sys.exit(1 if fails else 0)
