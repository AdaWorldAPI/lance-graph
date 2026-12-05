# Ontology field basis: the register law carried into VRL → Quack → BindStore (2026-12-05)

**Status:** TEST-PINNED (`crates/lance-graph-ontology/tests/field_basis_replay.rs`,
`src/field_basis.rs` unit tests, `registry.rs::replay_refuses_an_inconsistent_basis_record`).

## Six orderings, kept apart

| ordering | where it lives | guarantee before this change |
|---|---|---|
| class / entity-type id | `RegistryState::append`, `rows.len()+1` | monotone, never reused, within one registry life; a cold TTL rebuild walked files (`read_dir`) and subjects (`HashMap`) in unstable order, so it could remint |
| class field / register position | ClassView `fields(c)[i]` (N3 append-only) | declared order existed in the OGIT RDF lists and reached `Schema.properties` (local names only), then was **dropped at `append`**: the row kept `schema.name` only; `RegistryClassView` took fields from the caller |
| schema revision history | `MappingRow` per changed checksum | rows existed, no basis on them; no `fields_at` |
| Lance physical row order | `ontology_dictionary`, append-only | each flush re-appended every row (duplicates after a replay) |
| external source-event ordinal | Vector / OpenObserve | not this change |
| thought-git `(cycle, owner, stream_position)` | persist sink | not this change |

## What changed

- `MappingProposalKind::Entity { schema, fields }`: every producer states its
  ordered declaration (empty = declares none, `schema_rev` 0).
- `field_basis::next_basis`: same basis → no revision; new fields append;
  left-out fields stay as retired slots and can be revived; reorder,
  insert-before (covers compaction and position reuse) and duplicates are
  refused; labels never move a field.
- `MappingRow { schema_rev, field_basis }`, persisted as typed Arrow columns
  (`UInt32`, `List<Struct{predicate_iri, label, retired}>`), `SCHEMA_VERSION`
  2 → 3. Replay rebuilds the history from the rows' explicit revision numbers
  and refuses a missing revision, two bases for one revision, or a revision
  that moves a position.
- `RegistryClassView::from_registry`: `fields` = latest revision, `fields_at`
  = every revision, from the record. ClassId = the registry's entity type.
- TTL: declared order = mandatory, optional, indexed lists, each in
  `rdf:first/rest` order, first occurrence kept. Subjects in first-appearance
  order, files in path order.
- Flush appends only rows the dictionary does not hold.

Disable runs red (11): reorder, insert-before, compaction, label sort, no
`fields_at`, hash subject order, flush-all, `schema_rev` dropped on read,
no rebuild on replay (+ the two unit-level law tests).

OPEN:
- Cold rebuild without the record (no cache, or a `SCHEMA_VERSION` bump,
  which wipes the cache, including this one's) from a TTL that gained a field
  mid-list moves positions silently: the TTL is not an allocation record.
  Pinned as an `#[ignore]` reproducer.
- A hydration whose proposal was refused still stores the TTL root checksum,
  so the next boot skips it; the basis stays the recorded one.
- VRL `lanes()` / `exec` compare `predicate_iri` strings once per run (not
  per row). Removing it needs DT64 to expose its `BasisDigest` on
  `LaneBinding`.
- `attr_local_name` splits a full `http://` IRI at the scheme colon, so
  `Schema.properties` names are wrong for full IRIs; field labels use
  `iri_local_name` instead. Not fixed (pinned behaviour elsewhere unread).
- Source-event ordinals for Vector / OpenObserve replay are a separate
  ordering, not addressed.

Review round (CodeRabbit, 9 findings, all fixed; 7 disable runs red):
a flush rewrites the whole record when a held row changed in place
(`attach_*`) or the dictionary was invalidated, else appends; provenance is
not attached for a refused declaration; replay refuses a basis naming a
predicate twice; RDF lists follow named cells and a list that does not
reach `rdf:nil` fails the file instead of registering a prefix; a
within-list repeat reaches the law (refused), a cross-list repeat keeps its
first place; VRL refuses a label two fields share; `from_registry` is a
documented snapshot.
