"""Small exact independent differential and bounded recursion experiment."""

import collections as co
import csv
import itertools as it
import random
import statistics
import time

rng = random.Random(2160)


def apply(a, x):
    return [sum(ai * xi for ai, xi in zip(row, x, strict=True)) for row in a]


def kron(a, b):
    return [u * v for u in a for v in b]


def operator_trial(n, r):
    # Independent reference explicitly expands K. Left and right have different sizes.
    m = n + 1

    def vec(size):
        return [rng.randrange(4) for _ in range(size)]

    x, y = vec(n), vec(m)
    ops = [([vec(n) for _ in range(n)], [vec(m) for _ in range(m)]) for _ in range(r)]
    mat = [
        [
            sum(a[i][j] * b[k][l] for a, b in ops)
            for j, l in it.product(range(n), range(m))
        ]
        for i, k in it.product(range(n), range(m))
    ]
    dense = apply(mat, kron(x, y))
    terms = [(apply(a, x), apply(b, y)) for a, b in ops]
    assert sum(dense) == sum(sum(u) * sum(v) for u, v in terms)
    assert dense == [
        sum(u[i] * v[j] for u, v in terms) for i, j in it.product(range(n), range(m))
    ]
    # A shared variable is an equality constraint, including across terms.
    assert sum(dense[i * m + i] for i in range(n)) == sum(
        sum(a * b for a, b in zip(u, v)) for u, v in terms
    )
    # Apply the same sum twice. Term count is an upper bound, not a minimal rank.
    assert sum(apply(mat, dense)) == sum(
        sum(apply(a, u)) * sum(apply(b, v)) for u, v in terms for a, b in ops
    )


def expand(edges, source, depth):
    # Keep observational provenance. A path is a tuple of edge ordinals.
    paths = [(source, ())]
    for _ in range(depth):
        paths = [
            (v, p + (i,)) for x, p in paths for i, (u, v) in enumerate(edges) if u == x
        ]
    return paths


def backward(edges):
    ix = co.defaultdict(list)
    for i, (u, v) in enumerate(edges):
        ix[v].append((u, i))
    return ix


def magic(ix, goals, source, depth):
    # Adornment reach(bound source, bound X, depth).
    # Propagate demands only. Each matching observation still contributes.
    demand = [set(goals)]
    if depth == 0:
        return {v: int(v == source) for v in demand[0]}
    for _ in range(depth):
        demand.append({u for v in demand[-1] for u, _ in ix.get(v, ())})
    counts = {source: 1}
    for need in reversed(demand[:-1]):
        counts = {v: sum(counts.get(u, 0) for u, _ in ix.get(v, ())) for v in need}
    return counts


def exhaustive(edges, source, depth):
    counts = {source: 1}
    for _ in range(depth):
        nxt = co.Counter()
        for u, v in edges:
            nxt[v] += counts.get(u, 0)
        counts = nxt
    return counts


def check():
    for _ in range(120):
        operator_trial(rng.randrange(1, 5), rng.randrange(1, 5))
    # Equal projections, opposite joint support.
    diag = {(0, 0), (1, 1)}
    off = {(0, 1), (1, 0)}
    assert not diag & off and [set(t) for t in zip(*diag)] == [
        set(t) for t in zip(*off)
    ]
    edges = [(0, 1), (0, 1), (1, 2), (2, 2), (2, 2)]
    assert len(expand(edges, 0, 6)) == 32
    assert magic(backward(edges), [2, 2], 0, 6) == {2: 32}
    # Boolean closure reaches a finite fixed point despite walk growth.
    seen = {0}
    while new := {v for u, v in edges if u in seen} - seen:
        seen.update(new)
    assert seen == {0, 1, 2}
    for _ in range(250):
        edges = [(rng.randrange(6), rng.randrange(6)) for _ in range(12)]
        d = rng.randrange(6)
        paths = expand(edges, 0, d)
        wanted = [1, 1, 3]
        assert len(paths) == len(set(paths))
        assert magic(backward(edges), wanted, 0, d) == {
            v: sum(x == v for x, _ in paths) for v in wanted
        }
    # Same X, same 2 Y witnesses, 4 distinct observations, different attribution.
    for ys in ([7, 7, 7, 8], [7, 8, 8, 8]):
        facts = list(enumerate((y, 0) for y in ys))
        witnesses = [(i, y) for i, (y, x) in facts if y in {7, 8} and x == 0]
        assert (bool(witnesses), len(set(y for _, y in witnesses)), len(witnesses)) == (
            True,
            2,
            4,
        )
        assert [i for i, y in witnesses if y == 7] == list(range(ys.count(7)))


def forward(source, adjacency, depth, goals):
    counts = {source: 1}
    for _ in range(depth):
        vals = co.Counter()
        for u, w in counts.items():
            for v, _ in adjacency[u]:
                vals[v] += w
        counts = vals
    return {v: counts[v] for v in goals}


def median(f):
    a = []
    for _ in range(21):
        t = time.perf_counter_ns()
        f()
        a.append(time.perf_counter_ns() - t)
    return statistics.median(a)


def operators():
    # Identical bag COUNT after t steps. Deliberately keep every term.
    n = 8
    with open("operators.csv", "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "n",
                "r",
                "steps",
                "terms",
                "dense_build_ns",
                "dense_ns",
                "fact_ns",
                "count",
            ]
        )
        for r in (1, 2, 4, 8):

            def matrix():
                return [[rng.randrange(3) for _ in range(n)] for _ in range(n)]

            ops = [(matrix(), matrix()) for _ in range(r)]
            x, y = [rng.randrange(4) for _ in range(n)], [
                rng.randrange(4) for _ in range(n)
            ]

            def build():
                return [
                    [
                        sum(a[i][j] * b[k][l] for a, b in ops)
                        for j, l in it.product(range(n), repeat=2)
                    ]
                    for i, k in it.product(range(n), repeat=2)
                ]

            mat = build()
            costs = median(build)
            for steps in (1, 2, 3):

                def dense():
                    v = kron(x, y)
                    for _ in range(steps):
                        v = apply(mat, v)
                    return sum(v)

                def fact():
                    terms = [(x, y)]
                    for _ in range(steps):
                        terms = [
                            (apply(a, u), apply(b, v)) for u, v in terms for a, b in ops
                        ]
                    return sum(sum(u) * sum(v) for u, v in terms)

                assert dense() == fact()
                writer.writerow(
                    [n, r, steps, r**steps, costs, median(dense), median(fact), fact()]
                )


if __name__ == "__main__":
    check()
    operators()
    with open("recursion.csv", "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "bound_targets",
                "edges",
                "depth",
                "index_ns",
                "full_ns",
                "magic_ns",
                "forward_index_ns",
                "forward_ns",
            ]
        )
        edges = [(i, (i + j) % 1024) for i in range(1024) for j in (0, 1, 1, 2)]
        ix = backward(edges)
        prep = median(lambda: backward(edges))
        build = lambda: backward([(v, u) for u, v in edges])
        fw = build()
        fprep = median(build)
        for k in (1, 16, 128, 512, 1024):
            goals = range(5, 5 + k) if k < 1024 else range(k)

            def full():
                got = exhaustive(edges, 0, 6)
                return {v: got[v] for v in goals}

            def demand():
                return magic(ix, goals, 0, 6)

            fwd = lambda: forward(0, fw, 6, goals)
            assert full() == fwd() == demand() and sum(full().values()) > 0
            writer.writerow(
                [
                    k,
                    len(edges),
                    6,
                    prep,
                    median(full),
                    median(demand),
                    fprep,
                    median(fwd),
                ]
            )
    print("120 operator trials and 250 recursion differentials passed")
