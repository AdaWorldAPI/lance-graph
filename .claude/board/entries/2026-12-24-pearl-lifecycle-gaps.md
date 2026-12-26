# 2026-12-24 — D-PEARL-LIFECYCLE-0: the Pearl bits go up with the evidence, and only partly come down

**Status:** TEST-PINNED (`lance-graph-planner/tests/pearl_lifecycle_gaps.rs`, 8 tests). Tests only; `src/` and the CausalEdge64 layout are unchanged. Found in EXO-654 (HELIX-LEARN-CC-014).

## What is pinned

| question | today | reading |
|---|---|---|
| the only mediator is withdrawn | the edge keeps `IndirectKnown`; an edge that never saw it says `IndirectUnknown` over the same evidence | OPEN GAP: no evidence-checked operator lowers topology. `with_topology` is a raw writer. The derivation ledger and `scent` already see the loss |
| another mediator still holds | stays `IndirectKnown`, whichever of the two is lost | right; a repair must keep it |
| the mediator comes back; the withdrawal is told twice | hydrates again; nothing more changes | right |
| the edge is asked another question, then `retract` | `Causes` falls to `Related` although the trial stands | OPEN GAP, a caller contract nothing checks: "use the edge's own operator" is documented, but neither edge nor measurement names the question that earned the certificate |
| the certificate's own trial is withdrawn or refuted | falls | right |
| the trial of one relation offered to another edge | certifies it | OPEN GAP, scope mismatch: `Reading` checks class and rail; `CertificationModel` has no relation identity, `AuditedRelation` has one |
| `hydrate` alone | never moves a certification (576 cases) | right |

The `open_gap_*` tests turn red when a gap is closed, and say so.

Eight deliberate breaks of `pearl.rs`, each red in the expected tests. The alternative-mediator test missed one at first, because the second mediator hydrated the edge again after the first had lowered it; it now withdraws each of the two in turn.

## OPEN

- Who lowers topology, and from which signal. The signal exists; no writer uses it.
  - ⊘ 2026-12-26: answered by `pearl::dehydrate`, from the sealed chain (`2026-12-26-pearl-dehydrate.md`).
- Whether evidence should carry its relation, or the caller proves the match.
  - ⊘ 2026-12-26: evidence can carry it, `CertificationModel::about`; it is not mandatory yet (`2026-12-26-evidence-names-its-relation.md`).
