#!/usr/bin/env python3
"""Source withdrawal vs individual edge withdrawal. Requires Python 3 and NumPy.
Each possible directed edge has one fixed source. Absent edge withdrawals
are no-ops. The observable is the entire set reachable from a fixed root.
This is a finite reference check, not a production algorithm or a timing.
"""
from collections import Counter
from itertools import combinations
import numpy as np


def reached(n, edges):
    live = {0}
    while True:
        follow = {v for u, v in edges if u in live}
        if follow <= live:
            return sum(1 << v for v in live)
        live.update(follow)


def partitions(i, m, blocks=()):
    """Enumerate all partitions of the m labelled edges, ignoring source names."""
    if i == m:
        yield blocks
        return
    bit = 1 << i
    for j, b in enumerate(blocks):
        yield from partitions(i+1, m, blocks[:j]+(b|bit,)+blocks[j+1:])
    yield from partitions(i+1, m, blocks+(bit,))


def all_graphs(n):
    edges = [(u, v) for u in range(n) for v in range(1, n) if u != v]
    m = len(edges)
    graphs = np.arange(1 << m)
    reach = np.array([reached(n, [e for j,e in enumerate(edges) if g >> j & 1])
                      for g in range(1 << m)], dtype=np.uint8)
    # Row F is the exact answer for every graph G after deleting the edges F.
    table = reach[graphs[None,:] & ~graphs[:,None]]
    hist = Counter()
    for parts in partitions(0,m):
        deleted = [0]
        prev = len(set(reach))
        for h in range(1,len(parts)+1):
            # Blocks are disjoint, so addition is bitwise union.
            deleted.extend(map(sum, combinations(parts,h)))
            signatures = np.ascontiguousarray(table[deleted,:].T)
            # Exact byte-string equality. Each new column can only split classes.
            count = len(np.unique(signatures.view(np.dtype((np.void,len(deleted))))))
            if prev == count:
                # The partition is now closed under every single event.
                assert h-1 <= min(len(parts)-1, n*n//4-1)
                if len(parts) == m:
                    assert h-1 == n-2
                hist[h-1] += 1
                break
            prev = count
        else:
            raise AssertionError("With every source withdrawn all graphs are empty")
    print(n, 'vertices',len(graphs),'graphs',sum(hist.values()),
          'partitions. Saturation horizon -> partitions',dict(sorted(hist.items())))
    assert max(hist) == (n*n)//4-1


def sharp_pair(n):
    # Source X binds the internal edges and the extra direct edge in G.
    # Each other left-to-right edge has a separate source of its own.
    left = range(n//2)
    right = range(n//2,n)
    t = n-1
    internal = [(0,u) for u in left if u != 0] + [(v,t) for v in right if v != t]
    cross = [(u,v) for u in left for v in right if (u,v) != (0,t)]
    assert len(cross) == (n*n)//4-1
    diff = []
    for mask in range(1<<len(cross)):
        rest = [e for i,e in enumerate(cross) if not (mask >> i & 1)]
        for withdraw_x in (False,True):
            h = rest if withdraw_x else rest+internal
            g = rest if withdraw_x else h+[(0,t)]
            if reached(n,g) != reached(n,h):
                diff.append((mask,withdraw_x))
    assert diff == [((1<<len(cross))-1,False)]
    print(n,'vertices, sharp pair, all',2<<len(cross),'event subsets, first difference',len(cross))


if __name__ == '__main__':
    for n in (3,4):
        all_graphs(n)
    for n in range(3,9):
        sharp_pair(n)
