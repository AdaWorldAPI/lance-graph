# The ontology's ClassView binds in a DT64 BindStore; VRL runs over it (2026-12-04)

**Status:** TEST-PINNED. `lance-graph-ontology/tests/bindstore_seam.rs`.

- `RegistryClassView` (over an `OntologyRegistry`) is registered into a
  `BindStore` at `view_class(classid)`; `resolve` returns the ontology's own
  field slice (pointer-equal, no copy). A schema field count the ontology does
  not carry, and a class it carries no fields for, are refused.
- Lanes bound through that view (`bind_lanes`), and a VRL recipe compiled
  against the ontology's labels, count equal to a direct scan (mask-risc).
- DT64, VRL and mask-risc are dev-dependencies of the ontology crate only; its
  runtime graph is unchanged. No second registry: the store is the registry.
- Disable runs red: the view answers no fields; the view drops a field; VRL
  binds every label to field 0.

OPEN:
- Quack's `Binder` needs a table catalog, a validity plane and a value
  codebook. Those are the source's (intake, SAP, dir-sim implement one), not
  the ontology's. A source's binder could read field names through the
  ontology's view; not built.
- `RegistryClassView`'s field sets are supplied by the caller (the deferred
  D-CLS enumeration), and its DOLCE lookup keys the registry's append-order
  id, not the concept (pinned in `class_resolver.rs`).
