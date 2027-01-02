"""Write `shop.rows.tsv`, `shop.files.tsv` and `expected.tsv` beside this file.

    python make.py        # needs graphify with `export codegraph`

The store is the exporter's. `expected.tsv` is not: it is Graphify's own
`affected_nodes` (depth 2, default relations) and NetworkX's shortest path
lengths, run on a multigraph of the same extraction, so the reader is compared
with an implementation that shares nothing with it. Graphify's step from a
method to the supertype method it overrides is turned off: it joins labels, which
the row walk does not do.
"""
import tempfile
from pathlib import Path

import networkx as nx
from graphify import affected
from graphify.exporters.codegraph import to_codegraph
from graphify.extract import extract

here = Path(__file__).parent
src = here / "src"
with tempfile.TemporaryDirectory() as cache:
    x = extract(sorted(src.glob("*.py")), root=src, cache_root=Path(cache))
to_codegraph(x, here, namespace="shop", root=src)

g = nx.MultiDiGraph()
g.add_nodes_from((n["id"], n) for n in x["nodes"])
g.add_edges_from((e["source"], e["target"], e) for e in x["edges"])
affected._overridden_members = lambda *_: []
names = sorted(n["id"] for n in x["nodes"])
with open(here / "expected.tsv", "w", encoding="utf-8", newline="\n") as out:
    for n in names:
        hits = sorted((h.node_id, h.depth) for h in affected.affected_nodes(g, n, depth=2))
        print("affected", n, ",".join(f"{h}@{d}" for h, d in hits), sep="\t", file=out)
    rel = set(affected.DEFAULT_AFFECTED_RELATIONS)
    flat = nx.DiGraph((s, t) for s, t, d in g.edges(data=True) if d["relation"] in rel)
    flat.add_nodes_from(names)
    for a in names:
        far = nx.single_source_shortest_path_length(flat, a)
        print("paths", a, ",".join(f"{b}@{far[b]}" for b in sorted(far)), sep="\t", file=out)
