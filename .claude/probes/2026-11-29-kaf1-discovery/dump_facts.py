"""Write call/binop/loop facts for every local function of a Charon LLBC, as TSV:
   call <f> <g>      (g may be a non-local function, named by path)
   binop <f> <op>
   loop <f>
   local <f>"""
import json, sys
d = json.load(open(sys.argv[1])); t = d["translated"]; fd = t["fun_decls"]
def nm(v):
    out = []
    for e in v:
        if "Ident" in e: out.append(e["Ident"][0])
        elif "Impl" in e: out.append("{impl}")
        else: out.append(next(iter(e)))
    return "::".join(out)
funs = {it["key"]["Fun"]: nm(it["value"]) for it in t["item_names"] if "Fun" in it["key"]}
rows = set()
def walk(f, x):
    if isinstance(x, dict):
        if "Call" in x and isinstance(x["Call"], dict):
            k = x["Call"]["call"]["func"]
            if "Regular" in k and "Fun" in k["Regular"]["kind"]:
                rows.add(("call", f, funs.get(k["Regular"]["kind"]["Fun"], "?")))
        if "BinaryOp" in x:
            op = x["BinaryOp"][0]
            rows.add(("binop", f, op if isinstance(op, str) else next(iter(op))))
        if "Loop" in x: rows.add(("loop", f, ""))
        for v in x.values(): walk(f, v)
    elif isinstance(x, list):
        for v in x: walk(f, v)
crate = t["crate_name"]
for f in fd:
    if not f: continue
    n = funs.get(f["def_id"], "")
    if not n.startswith(crate + "::"): continue
    rows.add(("local", n, ""))
    walk(n, f.get("body"))
# A closure defined inside f runs only when f (or something f hands it to)
# invokes it; Charon names it `<f>::{impl}::call_once` / `call_mut` / `call`.
# Higher-order calls are not Call statements, so record the edge explicitly.
locals_ = [r[1] for r in rows if r[0] == "local"]
for g in locals_:
    for tag in ("::{impl}::call_once", "::{impl}::call_mut", "::{impl}::call"):
        if g.endswith(tag):
            parent = g[: -len(tag)]
            if parent in locals_:
                rows.add(("call", parent, g))
            break
with open(sys.argv[2], "w") as o:
    for r in sorted(rows): o.write("\t".join(r) + "\n")
print(len(rows), "facts,", sum(1 for r in rows if r[0] == "local"), "local functions")
