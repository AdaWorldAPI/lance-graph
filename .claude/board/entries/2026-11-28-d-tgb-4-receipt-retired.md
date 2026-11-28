# 2026-11-28 — D-TGB-4 retired: replay is class-governed, not receipt-based

**Status:** SUPERSEDED (D-TGB-4). DECISION / SCOPE / BASIS recorded on EXO-379 (operator clarification 2026-11-28: schema and behaviour are mandatory classes; replay is executing the same admitted behaviour against the same class-qualified sealed reference space).

`receipt.rs` and its tests are removed from `lance-graph-thought-git`. Each field had a native home already: `base` → the sealed Lance version (`LanceCycleWriter`); `program` → `MethodRef` (class, `MethodId`, `SigRev`, binding digest), immutable under `BehaviourImmutable`; `inputs` → `MethodBinding.on/reads` and effect targets, admitted against `ClassSchema`; `seed`/`ExecConfig` → `Arg::Const` in the method (covered by the binding digest) or a lens word (`AlgebraImmutable`); `sources`/`output` folds and `MetadataTable`/`CommitWitness` → the landed cycle's `(cycle, batch_hash)` reconciliation (a second write is forbidden, E-ACK-ELIMINATED-1); `captured_in` → live W membership only (G12); `roots` → provenance in the data. `VersionStore` was a stand-in for Lance.

OPEN: the durable thought identity (`ThoughtCommitId`, EXO-148) is the one field with no native home; it is an identity question, not a reason for a receipt. There is no replay fixture: a sealed version is static, so replay is reading it, and nothing is built or tested for it.
