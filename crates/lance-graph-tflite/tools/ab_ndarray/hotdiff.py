"""For hot consumer/ndarray functions: are A and B identical once code
layout is normalized (asmnorm.py: branch/call target addresses and
rip-relative displacements only; immediates, offsets and callees are kept)?"""
import os, re, sys, difflib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asmnorm import funcs
a,b=funcs(sys.argv[1]),funcs(sys.argv[2])
hot=[n for n in a if re.search(r"lance_graph_tflite::(resident|kernels|lanes|exec|certify)|ndarray::",n)]
same=[n for n in hot if n in b and a[n]==b[n]]
diff=[n for n in hot if n in b and a[n]!=b[n]]
print(f"hot functions {len(hot)}: identical modulo addresses {len(same)}, differing {len(diff)}, missing in B {len([n for n in hot if n not in b])}")
for n in diff:
    d=[l for l in difflib.unified_diff(a[n],b[n],lineterm="",n=0) if l[:1] in "+-" and l[:3] not in ("+++","---")]
    print(f"  {n[:110]}  ({len(a[n])} -> {len(b[n])} insns, {len(d)} changed lines)")
print("identical:", ", ".join(sorted(x.split("::")[-1][:40] for x in same if "resident" in x or "kernels::" in x))[:900])
