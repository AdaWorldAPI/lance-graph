# VRL recipes lower through Quack; a recipe is ordered config (2026-12-04)

**Status:** TEST-PINNED.

`lance-graph-vrl` keeps its parser, its `ClassView` name resolution and its
DT64 witness (`LaneBinding::borrow_all_present`), and no longer lowers to
mask-risc itself. A recipe's population is two Quack filters, kept and
dropped (a term drops where its comparison holds and the field is present; an
absent field leaves the row unknown), and each terminal is one
`lance_graph_quack::Query`: `Count`, `SumI32`, `Rows`, and the unknown count
as `And(Not(kept), Not(dropped))`. `lance_graph_quack::lower` builds the
program.

What a compiled recipe holds is ordered configuration, never rows: the fields
it reads (operand `i` is `reads[i]`), its drop terms, its outputs in name
order. `tests/ordering.rs` pins the observable half: outputs in name order
whatever the statement order, `Rows` columns following them, the read set
independent of statement order, statement order deciding what a path reads,
abort order not changing kept / unknown / sum.

- Parity: the direct lowering stays as a test oracle;
  `the_quack_lowering_answers_what_the_direct_lowering_answered` (count,
  unknown, sum, kept mask; absent fields, a partial tail word, every text-code
  case). Full VRL suite green, both upstream differentials (Vector, O2) green;
  consumers vector / enrichment / ontology green.
- Found by the alloc test: `materialize_rows` ran two programs over one
  scratch sized for the first. The unknown query nests deeper, so it is sized
  for the wider now.
- Cost: prepare bookkeeping is 2729 / 7651 bytes (count / materialize), up
  from 1573 / 3316; constant in n, and the prepared accepting path still
  allocates nothing.
- Disable runs red: kept ignoring absent fields; the code-0 presence test
  inverted; unknown ignoring dropped; one scratch sized for keep only;
  outputs reversed; aborts not read; assignment not rebinding a path; only the
  first abort lowered.

The ontology side (`lance-graph-ontology/tests/bindstore_seam.rs`) only shows
that `RegistryClassView` plugs into a `BindStore` and VRL. Its field sets
are supplied by hand on an empty registry; nothing there comes from RDF/OWL.

OPEN:
- ⊘ 2026-12-05: the ordered field list is now carried, see
  `2026-12-05-ontology-field-basis-register-law.md`. Not by `rdfs:domain`
  (unordered in OWL; never a register order) but by an explicit ordered
  declaration (the OGIT attribute lists), checked by the append path.
- Quack's `Binder` (table catalog, validity plane, codebook) is the source's,
  not the ontology's; not wired here.
