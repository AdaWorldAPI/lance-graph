# Graphify as one more producer of the Codegraph store, and the rows read as a graph

**Status:** measured. Code: `crates/lance-graph-codegraph/src/occurrences.rs`, and the exporter
`graphify export codegraph` in the graphify fork.

## What was found

- **The store format was already the meeting point.** `ruff_charon` (compiler) and `ruff_codegraph`
  (source) write it. Graphify's tree-sitter extraction fits without a format change: a call matched
  by name is `CALLS_NAMED`, as in `ruff_codegraph`, and no relation gets a predicate the reader
  takes as compiler-confirmed.
- **Graphify's own graph loses facts.** NetworkX `DiGraph` keeps one relation per node pair. On
  Graphify's own source the build drops 700 of its (source, target, relation) facts, 589 of them
  calls. A nested function that its parent contains and calls keeps only `contains`, so
  `graphify affected "inner()"` answers "No affected nodes found". 1,026 of 6,673 depth-2 answers miss
  a dependent that the extraction has. On `lance-graph/crates` the effect is small: 3 of 1,500
  sampled answers. So the exporter reads the extraction, not `graph.json`.
- **The rows are the edges.** The `subject` and `object` lanes answer depth-bounded "affected" and a
  witnessed shortest path through a pointer table of row numbers. No adjacency holds a value.
- **The graded queries do not see name-matched calls.** `callers` of a symbol that only
  `CALLS_NAMED` rows call returns three empty masks. That is the ruling on derived edges
  (EXO-233), and it reads as "no callers" to anyone who does not know it. The row walk is where
  to ask; the masks are unchanged.

## Measured

Graphify 0.9.140, AST extraction only. One AVX-512 container core, release build. Times are of this
machine.

| store | rows | symbols | bind | walk, depth 2: p50 / p95 / max | NetworkX `affected`: p50 / p95 / max |
|---|---|---|---|---|---|
| graphify | 30,643 | 6,673 | 320 µs | 0.9 / 1.2 / 1.6 µs | 14.9 / 98.5 / 1,083 µs |
| `lance-graph/crates` | 373,920 | 77,862 | 4,400 µs | 8.1 / 13.1 / 27.4 µs | 20.5 / 94.3 / 3,770 µs |

Without a depth the largest walk over `lance-graph/crates` took 68 µs. Process memory: 101 MiB peak
with the cube, against 448 MiB for Python holding the graph.

The first version folded `mask_gather_u32_under` and `mask_scatter_or_u32` over all admitted rows
per step. Its answers were the same and it took up to 3,864 µs, because each step asked again which
rows name a symbol. The table answers that once per binding. The fold stays as a test oracle.

## Compared with

- Graphify's `affected_nodes` over a multigraph of the same extraction: 0 differences in
  symbol or step, all 7,872 symbols of two stores and 1,500 sampled of the third, at depth 2 and 6.
- NetworkX shortest path lengths: 0 differences in 6,000 pairs (580 connected).
- `Codegraph::impact`: an unbounded walk over `CALLS_RESOLVED` is its confirmed mask.

## Open

- **The bind is milliseconds on the large store.** It runs once per opened store and relation set,
  not per query, but no exception in `CLAUDE.md` names it.
- **Overrides.** Graphify also steps from a method to the supertype method it overrides. That joins
  `INHERITS` with equal labels and is not in the walk; 14 of the 1,500 sampled answers differ by it.
- **No compiler store of the same source was available,** so how often a name match is right is not
  measured.
- Graphify's path choice among equally short paths (hub penalty, weakest hop) is not reproduced.
