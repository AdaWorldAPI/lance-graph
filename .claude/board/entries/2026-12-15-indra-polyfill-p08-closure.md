# INDRA polyfill round 8: `isa`/`partof` closure under cycles (IND-P08)

**Status:** MEASURED. INDRA `IndraOntology` executed in Python on a six-node
fixture; CoGEx `get_successors` / `get_predecessors` (CoGEx `f642c1c`)
TRANSCRIBED from the Cypher text, not executed. Script in
`.claude/harvest/indra-polyfill-crosswalk.md` §14. Witness:
`crates/lance-graph-xlog/tests/indra_p08_closure.rs`.

Fixture: A isa B, B isa C, C partof A (a cycle), D isa B, D isa A, E isa E
(a self-loop), D xref F.

## Findings

- **INDRA disagrees with itself.** `isa_or_partof(x, x)` is true on a cycle
  without a prebuilt closure (`_check_path` tests `child == target` before
  the visited set) and false after `_build_transitive_closure` (the cache
  comes from `get_parents`, which returns `visited - {source}`). The two
  modes differ on exactly A, B, C and E against themselves.
- **CoGEx `*1..` with `DISTINCT` is reflexive on a cycle;** it matches the
  native closure row.
- **Native:** `Cube::closure` (`edge⁺`); the irreflexive reading is `reach`
  from the node minus the node, named separately, never a cache-dependent
  change. `xref` is another relation.
- **Not reproduced:** the Cypher bag reading (one row per path) enumerates
  paths, which is not a fold.
- **Disable runs, all red:** the walk keeps its start (2 fail), `xref` joins
  the hierarchy (3).
