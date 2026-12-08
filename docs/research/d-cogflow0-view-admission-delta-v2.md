# D-COGFLOW-0 — View-facing admission v2: reference currency, method admission, placement

**Status:** PROPOSAL / ANALYSIS (docs only, no code changes in this PR).
**Date:** 2026-12-08. **Base:** `main @ 292be8ac` (incl. #2324, #2325).
**Supersedes:** `d-cogflow0-view-admission-delta-v1.md` (#2325), whose
direction was accepted with three findings. This revision resolves them.
D-ids: D-COGFLOW-0, D-DRDT-?, D-XLOG-W7-2.

## 0. What changed against v1 and why

v1 proposed `Cube::bag_count_view_admitted(method, words, table, view)` with
an internal `Self::check_view_space(view)?`. Review found three gaps:

1. **Reference currency (major).** `View { cube: u64, node: u32 }` stores no
   relation space, and the proposed signature received neither the original
   caller-held `Frame` nor expected spaces. Recomputing *current*
   `CubeLanes::space()` cannot detect drift: there is nothing to compare it
   against. Drift detection requires the original reference basis from the
   caller — exactly what `borrow_all_at(store, frames, source, positions,
   under)` already does with `under`.
2. **Method admission (major).** A fixture-built `MethodBinding` with the
   expected shape proves shape, not authority. DT64 already defines
   store-issued method authority: `BindStore::method_ref` issues a
   `MethodRef` carrying a `Stamp` with private fields (store identity +
   binding digest); `BindStore::admit` re-checks class, method, signature
   revision, guard witness, stored binding digest, then issuer
   (`lib.rs:1239-1271`). A fixture cannot forge the stamp's private fields
   (`lib.rs:385-387` — `compile_fail` documented). The shape check must run
   on the binding **returned by `admit`**, not on a caller-built value.
3. **Scope.** An admitted View terminal is a prerequisite, not the complete
   mixed-driver continuation (`internal View → external admitted composition
   → continued View → internal admitted terminal`). This document scopes
   itself to terminal admission and says so.

## 1. The concern separation, applied to placement

| | DT64 | DR |
|---|---|---|
| Question | What does the reference mean? | Where, under which version, does it lie? |
| Identity | Class, Field, Method | Global ↔ local position |
| Binding | BindStore, MethodRef/Stamp | Versioned reference (FrameStore) |
| Behavior | MethodBinding, algebra, effects | Schema-agnostic addressing |

XLOG knows the composition and its resident dependencies; Quack formulates
the relational access. The signature of `borrow_all_at` already *is* this
separation: `store` (DT: bound meaning), `frames` (DR: reference validity),
`source` (owner: resident data), `positions` (DR: addressed selection),
`under` (DR: original version). The view-facing terminal must have the same
shape, per dimension:

- **DR checks reference validity.** `FrameStore::check(frame)`
  (dr.rs:465) and `LaneBinding::check_positions_frame(frames, under)`
  (lane.rs:833-838) are reused **unchanged** — the caller hands in the frame
  its composition was made under; a stale frame refuses before anything
  runs.
- **DT64 checks meaning and method binding.** `BindStore::admit` returns the
  lawfully bound `&MethodBinding`; the shape check runs on that.
- **XLOG checks structural applicability to the composed View.** Cube
  identity (`node(view)?` → `ForeignView`), frame re-check over the cube's
  tiles (`check_frame`, cube.rs:884-892), and per-relation space currency —
  the one genuinely cube-specific check.
- **XLOG does not establish an alternative versioning system.** The relation
  space it compares is already the DR-facing row-order witness:
  `CubeLanes::space()` (lend.rs:60-71) = `(cube·rel, generation·Δlen)`,
  which moves with every logged edge and every refold even when the frame
  did not advance, and which two cubes over one table never share. The
  *caller* holds the space it composed under (it obtained lanes or closures
  at that time); the terminal compares held vs current. Comparison, not a
  new ledger.

## 2. The corrected terminal (source-backed)

```rust
impl Cube {
    /// Fold a composed View under an admitted method, with the
    /// LaneBinding::check discipline: EVERY refusal (identity, currency,
    /// authority) before ANY evaluation. Nothing is materialized.
    pub fn bag_count_view_admitted(
        &self,
        store: &BindStore,          // DT: bound meaning
        frames: &FrameStore,        // DR: reference validity
        r: &MethodRef,              // store-issued method authority
        words: impl Fn(AlgebraRef) -> Option<Word>,
        table: &MapTable,           // owner: resident data
        view: View,                 // the resident composition
        under: &Frame,              // DR: frame the caller composed under
        held_spaces: &[(RelId, CoordSpace)], // DR: spaces held at composition
    ) -> Result<Vec<i64>, ViewFoldRefusal> {
        // 1. identity: the view names THIS cube (ForeignView otherwise)
        self.node(view)?;
        // 2. DR currency: the caller-held frame is still current — the
        //    borrow_all_at half, reused unchanged (#2179)
        LaneBinding::check_positions_frame(frames, under)?;
        // 3. XLOG currency: cube frame over all its tiles (existing)
        self.check_frame(table)?;
        // 4. XLOG structural: every relation the view scans is still in the
        //    space the caller held at composition time (CubeLanes::space
        //    formula; drift = logged edge / refold the frame did not catch)
        self.check_held_spaces(view, held_spaces)?;   // ViewFoldRefusal::Space
        // 5. DT admission: the reference is lawfully bound — then and only
        //    then the shape check, on the binding admit RETURNED
        let binding = store.admit(r)?;                // ViewFoldRefusal::Method
        check_bag_count_shape(binding, words)?;       // ViewFoldRefusal::Shape
        // 6. the EXISTING terminal — same evaluation, no copy
        self.bag_count(table, view).map_err(ViewFoldRefusal::Cube)
    }
}
```

Differences from v1, point by point:

- `under` and `held_spaces` are **inputs**, not recomputed state. This is
  the missing original-reference basis (finding 1).
- `check_positions_frame` is called, not reimplemented (placement ruling:
  DR owns reference validity; #2179 already made it the shared helper).
- `store.admit(r)` replaces the fixture binding: the shape check consumes
  the binding DT64's BindStore vouches for (finding 2). `admit_routed` is
  the variant for callers holding a `RouteAt`; both exist and are used as-is
  (lib.rs:1214-1226, 1239-1271).
- `check_held_spaces` walks the view's `Node` graph to its scan leaves and
  compares each `(rel, CubeLanes::space()-equivalent)` against the caller's
  held value — cube-internal knowledge, hence XLOG (placement ruling).
  ~25 lines; no new types beyond the refusal enum.
- `check_bag_count_shape` is the v1 extraction, unchanged: `bag_count_admitted`
  calls it too, behavior identical.
- `ViewFoldRefusal` variants: `ForeignView`, `Frame`, `Space`, `Method`,
  `Shape`, `Cube` — one refusal per check, mirroring `Refused::{Binding,
  Program, Operands, …}` and `LaneRefusal`.

**Authorization boundary, stated not bridged (owner ruling, preserved):**
this function does not read EPI5 declarations. The EPI5 declaration basis
remains the caller's separate lawful obligation — exactly as `borrow_all_at`
leaves authorization to its caller. Method *admission* (is this method
lawfully bound?) is now genuinely established by `admit`; method
*authorization* (may this driver run it?) stays out of scope, as before.

## 3. Scope boundary, explicitly

This delta delivers: **internal View → admitted internal terminal**, with
reference currency and store-issued method authority visible in the
signature. It does NOT deliver the strong P1: an *external* driver proposing
a composition over the resident View and returning control for the terminal
fold. The two are different claims:

| Claim | Evidence required |
|---|---|
| Admitted terminal over a resident View | this delta + test-only witness |
| External composition over the same resident View (P1) | a driver path that composes via the owner's cube handle and hands the SAME View back — continuation identity, not equivalent execution |

Terminal admission is the prerequisite P1 folds through; accepting it is not
accepting P1.

## 4. Test-only witness extension (lance-graph-codegraph, cfg(test))

Extend the merged #2324 witness to fold the SAME composed View through
`bag_count_view_admitted`, where the MethodRef is issued by a real
`BindStore` holding the bag-count binding:

- `method_ref(class, method)` → `admit(r)` succeeds; admitted fold ==
  native fold == independent oracle (29 = 29 = 29);
- forged reference (stamp of another store) refuses `BindingMismatch` /
  `ForeignStore` before evaluation;
- signature-revision drift refuses `SignatureRevisionMismatch`;
- shape mismatch (one wrong step) refuses `Shape` after admission, before
  evaluation — admission and shape are visibly different gates;
- view from another cube refuses `ForeignView`;
- an edge logged between composition and fold refuses `Space` (the drift
  `under`-only checking could not catch); a stale `under` refuses `Frame`;
- certificate basis and UNBOUND controls unchanged; EPI5 declaration basis
  remains explicitly UNBOUND.

No public codegraph API. The driver double holds the View, its `under`
frame, and its held spaces — exactly the `borrow_all_at(positions, under)`
shape, generalized to a virtual composition.

## 5. What this is not

- No registry, no `Role::View`, no continuation token, no `Intake`
  reconstruction, no `ExternalSet`/`SetRef`, no new versioning ledger:
  spaces are compared, not recorded by XLOG.
- No speculative generic abstraction: no substrate-independent "space
  witness" trait is introduced; should one crystallize later across
  substrates, extraction follows the #2179 pattern — then, not now.
- No authorization invention; EPI5 basis and authorization stay with the
  caller; `CubeLanes::space()` replaces neither.
- #2160 semantics preserved: bag multiplicity, presence, original reference
  identity; composition runs nothing; the fold materializes nothing.

## 6. Open verification, flagged not assumed

The owner noted: whether the existing DR version history captures *every*
change of a composed cube relation remains to be shown concretely. The
witness's `Space` control (§4, logged-edge refusal) is the first direct
probe: if a change reaches the fold without advancing frame, generation or
Δlen, the witness must catch it — and if it cannot, that is a DR-coverage
finding, not something this delta may paper over.
