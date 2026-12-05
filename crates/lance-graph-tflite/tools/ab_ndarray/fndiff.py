"""Per-function comparison of two binaries' disassembly, addresses normalized.
usage: fndiff.py A.bin B.bin  -> summary + list of differing functions."""
import re, subprocess, sys, hashlib, collections
def funcs(path):
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-C", "-M", "intel", path],
                         capture_output=True, text=True, check=True).stdout
    fs, name, body = {}, None, []
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if m:
            if name: fs[name] = body
            name, body = m.group(1), []
        elif name and "\t" in line:
            ins = line.split("\t", 1)[1].strip()
            ins = re.sub(r"^(j\w+|call|jmp)\s+[0-9a-f]+", r"\1 T", ins)   # branch/call targets
            ins = re.sub(r"\b[0-9a-f]{6,}\b", "ADDR", ins)          # absolute targets
            ins = re.sub(r"<([^>+]*)\+0x[0-9a-f]+>", r"<\1+OFF>", ins)
            ins = re.sub(r"\[rip\+0x[0-9a-f]+\]", "[rip+DISP]", ins)
            ins = re.sub(r"# ADDR.*", "", ins).strip()
            body.append(ins)
    if name: fs[name] = body
    return fs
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
