"""python3 real_worlds.py trace.txt > real_worlds.txt
trace.txt: the XLOG session's export, pinned by Ada (lance-graph fd894ac5, sha256 d92e3c29...).
A[head][tail] = number of files stating the reference. Worlds E: the states after each of the last 16
nonempty mainline changes, all as changes to the state before them. Worlds S: one whole file withdrawn each."""
import sys, hashlib
from collections import Counter
raw = open(sys.argv[1], 'rb').read()
assert hashlib.sha256(raw).hexdigest().startswith('d92e3c29aa3231f1'), 'another trace'
tr = lambda c: tuple(map(int, c[1:].split(':')))
def edit(s, ch):
    s = set(s)
    for c in ch:
        if c[0] == '-': s.remove(tr(c))
        else: assert tr(c) not in s; s.add(tr(c))
    return s
states, roots = [], []
for ln in raw.decode().splitlines():
    k, *f = ln.split()
    if k == 'R': roots = list(map(int, f))
    elif k == 'I': states.append(edit(set(), f))
    elif k == 'C' and f: states.append(edit(states[-1], f))
W = lambda s: Counter((i, j) for _, i, j in s)
base, worlds = states[-17], states[-16:]
def out(a, letter, b, ws):
    for q, w in enumerate(ws):
        for (i, j) in sorted(set(b) | set(w)):
            if w[i, j] != b[i, j]: a.append(f'{letter} {q} {j} {i} {w[i, j] - b[i, j]}')
b = W(base); g = {}
for i, j in b: g.setdefault(i, []).append(j)
def reach(r):
    seen, q = {r}, [r]
    for i in q:
        for j in g.get(i, ()):
            if j not in seen: seen.add(j); q.append(j)
    return len(seen)
a = [f'A {j} {i} {n}' for (i, j), n in sorted(b.items())]
out(a, 'E', b, [W(s) for s in worlds])
big = [f for f, _ in Counter(f for f, _, _ in base).most_common(16)]
out(a, 'S', b, [W({t for t in base if t[0] != f}) for f in big])
a += [f'R {q} {r}' for q, r in enumerate(sorted(roots, key=lambda r: (-reach(r), r))[:16])]
print('\n'.join(a))
two = sum(1 for n in b.values() if n > 1)
print(f'{len(states)-1} nonempty changes; base {len(b)} edges, {two} stated by more than one file, most {max(b.values())}', file=sys.stderr)
