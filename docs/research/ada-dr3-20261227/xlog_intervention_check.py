#!/usr/bin/env python3
"""Independent finite checks for the XLOG intervention reply. Python 3.10+.
python xlog_intervention_check.py [path/to/shapes.txt]
All graphs are simple, directed, rooted at 0. No repository needed.
"""
from itertools import permutations, combinations
from collections import Counter
import sys
import ast


def check_seeds(path):
    def occurrences(atoms):
        return {v: {i for i, a in enumerate(atoms) if v in a}
                for v in set().union(*atoms)}

    def hierarchical(atoms):
        return all(not (a & b) or a <= b or b <= a
                   for a, b in combinations(occurrences(atoms).values(), 2))

    tally = Counter()
    with open(path, encoding='utf8') as src:
        for line in src:
            atoms, head = map(ast.literal_eval, line.strip().split('->'))
            if not hierarchical(atoms):
                continue
            tally['hierarchical_shapes'] += 1
            occ = occurrences(atoms)
            for x in head:
                ok = not any(occ[x] < other for other in occ.values())
                assert ok == hierarchical(atoms + [{x}])
                tally['preserved' if ok else 'broken'] += 1
    print('Unary seed test', dict(tally))


def bfs(n, edges):
    adj = [set() for _ in range(n)]
    for a,b in edges:
        adj[a].add(b)
    dist = {0:0}
    queue = [0]
    for v in queue:
        for w in adj[v]:
            if w not in dist:
                dist[w] = dist[v]+1
                queue.append(w)
    return dist


def build_index(edges, live, pred):
    # Classical rooted dominators, using small sets for the reference oracle.
    # This intentionally prioritizes clarity over preprocessing time.
    dom = {v: ({0} if not v else set(live)) for v in live}
    changed = True
    while changed:
        changed = False
        for v in live-{0}:
            new = {v} | set.intersection(*(dom[u] for u in pred[v]))
            if new != dom[v]:
                dom[v] = new
                changed = True
    # Retain only one preorder and, for each bridge, one subtree interval.
    children = {v: [] for v in live}
    for v in live-{0}:
        parent = max(dom[v]-{v}, key=lambda u:len(dom[u]))
        children[parent].append(v)
    order, spans = [], {}
    def dfs(v):
        begin = len(order)
        order.append(v)
        for w in children[v]:
            dfs(w)
        # A first arrival at v must enter from a predecessor reachable
        # without v. If there is only one, its incoming edge is mandatory.
        entries = [u for u in pred[v] if v not in dom[u]]
        if v and len(entries)==1:
            spans[entries[0],v] = (begin,len(order))
    dfs(0)
    return order,spans


def horizons(answers, k):
    for name in ('add','withdraw','both'):
        cur = list(answers)
        counts = [len(set(cur))]
        while True:
            classes, nxt = {}, []
            for g,state in enumerate(cur):
                key = [state]
                for i in range(k):
                    if name != 'withdraw':
                        key.append(cur[g | (1 << i)])
                    if name != 'add':
                        key.append(cur[g & ~(1 << i)])
                nxt.append(classes.setdefault(tuple(key), len(classes)))
            if len(classes)==counts[-1]:
                break  # partitions refine monotonically
            counts.append(len(classes))
            cur=nxt
        print(name, 'distinct states at horizons 0,1,... until stable', counts)


def check_graphs(n=4):
    universe = list(permutations(range(n),2))
    answers = []
    signatures = set()
    tally = Counter()
    for mask in range(1<<len(universe)):
        edges = {e for i,e in enumerate(universe) if mask & (1<<i)}
        d = bfs(n,edges)
        live = set(d)
        answers.append(frozenset(live))
        pred = {v:{u for u,w in edges if w==v and u in live} for v in live}
        order, spans = build_index(edges,live,pred)
        # Absent edges are no-ops, as in the withdrawal partition of intervene.py.
        signature = [frozenset(live)]
        for e in universe:
            i,j = spans.get(e,(0,0))
            lost = set(order[i:j])
            after = live - lost
            signature.append(frozenset(after))
            if e not in edges:
                assert not lost
                continue
            oracle = set(bfs(n,edges-{e}))
            assert after==oracle, (edges,e,after,oracle)
            tally['all_present_edge_deletions'] += 1
            u,v=e
            if v==0 or u not in live:
                continue
            earlier = sum(d[a]<d[v] for a in pred[v])
            safe = d[u]>=d[v] or earlier>1
            if safe:
                assert not lost
                tally['round_safe'] += 1
            else:
                tally['fallback_lost' if lost else 'fallback_unchanged'] += 1
        signatures.add(tuple(signature))
    print('Graph count', 1<<len(universe), 'distinct current + one-deletion answer tables', len(signatures))
    print('All answers match independent BFS',dict(tally))
    # Two individually harmless edge deletions can cut a node together.
    diamond = {(0,1),(0,2),(1,3),(2,3)}
    a,b = (1,3),(2,3)
    assert all(3 in bfs(n,diamond-{e}) for e in (a,b))
    assert 3 not in bfs(n,diamond-{a,b})
    print('Joint deletion control passed')
    horizons(answers, len(universe))


if __name__ == '__main__':
    check_graphs()
    if len(sys.argv)>1:
        check_seeds(sys.argv[1])
