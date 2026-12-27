"""Run python3 dr3_reuse.py trace.txt with the XLOG session's exported trace.
No checkout needed. Python integers. Every distinct (file,tail,head) is
one occurrence. This is a chosen bag semantics, not compiler call frequency
or a measure of independent evidence. Root must reach >= 8 nodes, including
itself, in the PRE-change graph. Only nonempty statement changes qualify.
Mainline and branches overlap, so their counts must not be pooled.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

def edit(old, changes):
    s = old.copy()
    for change in changes:
        triple = tuple(map(int, change[1:].split(':')))
        if change.startswith('-'):
            s.remove(triple)
        else:
            assert change.startswith('+') and triple not in s
            s.add(triple)
    return s

def graph(statements):
    weights = Counter((i,j) for file,i,j in statements)
    g = defaultdict(list)
    for (i,j), n in weights.items():
        g[i].append((j,n))
    return g, weights

def reach(g, r):
    seen = {r}
    queue = [r]
    for i in queue:
        for j,_ in g.get(i, ()):
            if j not in seen:
                seen.add(j)
                queue.append(j)
    return seen

def walks(g, r):
    # Vector for every length 0..4, including revisits.
    v = [{r: 1}]
    for _ in range(4):
        out = {}
        for i, count in v[-1].items():
            for j, w in g.get(i, ()):
                out[j] = out.get(j, 0) + count*w
        v.append(out)
    return v

def test(events, hist, roots):
    totals = Counter()
    witnesses = []
    for base, tip, changes in events:
        s = hist[base]
        t = edit(s, changes)
        a,x = graph(s)
        b,y = graph(t)
        presence = {i for i,j in x.keys() ^ y.keys()}
        delta = [(i,j,y[i,j]-x[i,j]) for i,j in x.keys() | y.keys() if x[i,j]!=y[i,j]]
        tails = {i for i,_,_ in delta}
        for r in roots:
            u = reach(a,r)
            if len(u) < 8:
                continue
            v = reach(b,r)
            p, q = walks(a,r), walks(b,r)
            rel = not u.isdisjoint(presence)
            weighted = not u.isdisjoint(tails)
            bounded = any(not z.keys().isdisjoint(tails) for z in p[:-1])
            # All four hop vectors stay identical iff each OLD input
            # vector gives zero correction under the effective edge delta.
            touched = False
            if bounded:
                for z in p[:-1]:
                    correction = Counter()
                    for i,j,w in delta:
                        correction[j] += z.get(i,0)*w
                    if any(correction.values()):
                        touched = True
                        break
            assert rel or u == v
            assert weighted or p == q
            assert touched == (p != q)
            diff = p[-1] != q[-1]
            totals.update(pairs=1, presence_scope=rel, reach_changed=u!=v,
                          weighted_scope=weighted, four_hop_scope=bounded,
                          any_vector_changed=touched, final_changed=diff,
                          same_reach_changed_final=(u==v and diff),
                          presence_scope_missed=(not rel and diff),
                          weighted_scope_missed=(not weighted and diff))
            if not rel and diff:
                witnesses.append((base,tip,r,sum(p[-1].values()),sum(q[-1].values()),delta[:1]))
    print(len(events), 'nonempty events')
    for key,n in totals.items():
        print(key, n)
    print('Presence misses (base,tip,root,old total,new total,first delta)')
    for row in witnesses:
        print(row)

def main(path):
    lines = [line.split() for line in Path(path).read_text().splitlines()]
    roots = list(map(int, lines[1][1:]))
    hist = [edit(set(),lines[2][1:])]
    mainline, branches = [], []
    for row in lines[3:]:
        if row[0] == 'C':
            if row[1:]:
                mainline.append((len(hist)-1,len(hist),row[1:]))
            hist.append(edit(hist[-1],row[1:]))
        else:
            assert row[0] == 'B'
            if row[3:]:
                branches.append((int(row[1]), int(row[2]), row[3:]))
    print('Mainline')
    test(mainline, hist, roots)
    print('Branches')
    test(branches, hist, roots)

if __name__ == '__main__':
    main(sys.argv[1])
