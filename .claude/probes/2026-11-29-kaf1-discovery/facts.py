"""KAF-1 fact extractor over Charon LLBC (in the style of CG-5's extract_defuse.py).
Per function: called functions, called trait methods, binary operators, loops."""
import json, sys, collections
d = json.load(open(sys.argv[1])); t = d["translated"]; fd = t["fun_decls"]
def nm(v):
    out = []
    for e in v:
        if "Ident" in e: out.append(e["Ident"][0])
        elif "Impl" in e: out.append("{impl}")
        else: out.append(next(iter(e)))
    return "::".join(out)
funs = {it["key"]["Fun"]: nm(it["value"]) for it in t["item_names"] if "Fun" in it["key"]}
traits = {it["key"]["TraitDecl"]: nm(it["value"]) for it in t["item_names"] if "TraitDecl" in it["key"]}
def walk(x, acc):
    if isinstance(x, dict):
        if "Call" in x and isinstance(x["Call"], dict):
            k = x["Call"]["call"]["func"]
            if "Regular" in k:
                kind = k["Regular"]["kind"]
                if "Fun" in kind: acc["call"][funs.get(kind["Fun"], kind["Fun"])] += 1
                elif "Trait" in kind:
                    tr = kind["Trait"]
                    meth = tr[1] if isinstance(tr, list) and len(tr) > 1 else "?"
                    acc["trait"][str(meth)[:40]] += 1
        if "BinaryOp" in x:
            op = x["BinaryOp"][0]
            acc["binop"][op if isinstance(op, str) else next(iter(op))] += 1
        if "Loop" in x: acc["loop"]["loop"] += 1
        for v in x.values(): walk(v, acc)
    elif isinstance(x, list):
        for v in x: walk(v, acc)
want = sys.argv[2:]
for i, f in enumerate(fd):
    if not f: continue
    n = funs.get(f["def_id"], "")
    if not any(n.endswith(w) for w in want): continue
    acc = collections.defaultdict(collections.Counter)
    walk(f.get("body"), acc)
    print(f"== {n}  (def {f['def_id']})")
    for k in ("call", "trait", "binop", "loop"):
        if acc[k]: print(f"   {k}: " + ", ".join(f"{a} x{c}" for a, c in sorted(acc[k].items(), key=str)))
