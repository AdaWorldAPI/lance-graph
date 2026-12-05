"""For hot consumer/ndarray functions: are A and B identical after stripping
every hex literal (addresses, displacements)? Print the first real diff."""
import re, subprocess, sys, difflib

def funcs(path):
    out = subprocess.run(["objdump","-d","--no-show-raw-insn","-C","-M","intel",path],capture_output=True,text=True,check=True).stdout
    fs,name,body={},None,[]
    for line in out.splitlines():
        m=re.match(r"^[0-9a-f]+ <(.*)>:$",line)
        if m:
            if name: fs[name]=body
            name,body=m.group(1),[]
        elif name and "\t" in line:
            ins=line.split("\t",1)[1].strip()
            ins=re.sub(r"#.*","",ins)
            ins=re.sub(r"<[^>]*>","<S>",ins)
            ins=re.sub(r"0x[0-9a-f]+|\b[0-9a-f]{4,}\b","H",ins)
            body.append(ins.strip())
    if name: fs[name]=body
    return fs
a,b=funcs(sys.argv[1]),funcs(sys.argv[2])
hot=[n for n in a if re.search(r"lance_graph_tflite::(resident|kernels|lanes|exec|certify)|ndarray::",n)]
same=[n for n in hot if n in b and a[n]==b[n]]
diff=[n for n in hot if n in b and a[n]!=b[n]]
print(f"hot functions {len(hot)}: identical modulo addresses {len(same)}, differing {len(diff)}, missing in B {len([n for n in hot if n not in b])}")
for n in diff:
    d=[l for l in difflib.unified_diff(a[n],b[n],lineterm="",n=0) if l[:1] in "+-" and l[:3] not in ("+++","---")]
    print(f"  {n[:110]}  ({len(a[n])} -> {len(b[n])} insns, {len(d)} changed lines)")
print("identical:", ", ".join(sorted(x.split("::")[-1][:40] for x in same if "resident" in x or "kernels::" in x))[:900])
