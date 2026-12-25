"""Bronze delivery: every provider line under bronze/ becomes one envelope {file, line_no, message[, expect_org]}.
The organization binding is the collector's configuration (here: bindings.json), never read from a record.
Usage: python3 -I feed.py <m365-silver dir>"""
import json, os, sys
base = sys.argv[1]; root = os.path.join(base, "bronze")
bind = json.load(open(os.path.join(base, "bindings.json")))
for dp, _, fs in sorted(os.walk(root)):
    for f in sorted(fs):
        p = os.path.join(dp, f); rel = os.path.relpath(p, root).replace(os.sep, "/")
        org = next((v for k, v in sorted(bind.items()) if rel.startswith(k)), None)
        for i, line in enumerate(open(p, encoding="utf-8", newline="\n"), 1):  # only LF ends a record, U+2028 does not
            line = line.removesuffix("\n")
            e = {"file": rel, "line_no": i, "message": line}
            if org: e["expect_org"] = org
            print(json.dumps(e, separators=(",", ":"), ensure_ascii=False))
