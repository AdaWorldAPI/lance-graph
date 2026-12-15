# INDRA polyfill round 8: `isa`/`partof` closure under cycles (IND-P08)

**Status:** MEASURED. INDRA `IndraOntology` (a subclass with a six-node
fixture) and the real CoGEx `Neo4jClient.get_successors` /
`get_predecessors` (CoGEx `f642c1c`) executed against a local Neo4j 5.26
server. Script in `.claude/harvest/indra-polyfill-crosswalk.md` §14.
Witness: `crates/lance-graph-xlog/tests/indra_p08_closure.rs`.

Fixture: A isa B, B isa C, C partof A (a cycle), D isa B, D isa A, E isa E
(a self-loop), D xref F.

## Findings

- **INDRA disagrees with itself.** `isa_or_partof(x, x)` is true on a cycle
  without a prebuilt closure (`_check_path` tests `child == target` before
  the visited set), and false after `_build_transitive_closure` (the cache
  comes from `get_parents`, which returns `visited - {source}`). Executed:
  the two modes differ on exactly A, B, C and E against themselves.
- **CoGEx `*1..` is reflexive on a cycle.** With `RETURN DISTINCT` each of
  A, B, C is its own ancestor and descendant; E reaches itself.
- **Without `DISTINCT` it is a bag of paths:** D reaches
  `[A, A, A, B, B, B, C, C]`.
- **Native:** `Cube::closure` (`edge⁺`) matches CoGEx's distinct reading;
  the irreflexive reading is a separate, named reading (closure without its
  diagonal), never a cache-dependent change. `xref` is another relation.
- **Disable runs, all red:** `xref` in the closure (4 fail), target check
  after the visited set (1), irreflexive reading keeps its diagonal (2), bag
  adapter without backtracking (1). The last one first stayed green: no node
  had two parents, so the fixture gained D isa A and was re-executed.

## Open

- `queries.py` `_get_mesh_child_terms` and the MLA gene-set queries use the
  same pattern; they are not run separately here.
