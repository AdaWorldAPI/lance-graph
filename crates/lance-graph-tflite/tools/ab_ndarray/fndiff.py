"""Per-function comparison of two binaries' disassembly, code layout
normalized by asmnorm.py (target addresses and rip displacements only).
usage: fndiff.py A.bin B.bin  -> summary + list of differing functions."""
import os, sys, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asmnorm import funcs
a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
h = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest()
same = [n for n in a if n in b and h(a[n]) == h(b[n])]
diff = [n for n in a if n in b and h(a[n]) != h(b[n])]
oa = [n for n in a if n not in b]; ob = [n for n in b if n not in a]
print(f"functions A {len(a)}  B {len(b)}  identical {len(same)}  differing {len(diff)}  only-A {len(oa)}  only-B {len(ob)}")
print(f"instructions A {sum(map(len,a.values()))}  B {sum(map(len,b.values()))}")
def show(title, xs, d):
    print(f"--- {title} ({len(xs)})")
    for n in sorted(xs)[:60]: print(f"  {len(d[n]):>6}  {n[:160]}")
show("differing (A sizes)", [n for n in diff if True], a); show("only in A", oa, a); show("only in B", ob, b)
for n in diff:
    ca, cb = collections.Counter(i.split()[0] for i in a[n] if i), collections.Counter(i.split()[0] for i in b[n] if i)
    delta = {k: cb[k]-ca[k] for k in set(ca)|set(cb) if cb[k]!=ca[k]}
    print(f"  mnemonic delta {n[:90]}: {dict(sorted(delta.items()))}")
