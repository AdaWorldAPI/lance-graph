# EXO-547 P1 — Zero-Copy Virtual Relations over Replayable Versioned Immutability

**Status:** RESEARCH ONLY (no implementation, no ownership changes) · **Date:** 2026-12-17
**Pin:** `d97ab78b5dd0cb570b72cfd4a337c5a32cbd57e2` — every citation read at the pin.
**Deliverable:** `docs/research/p1-zero-copy-versioned-register-20261217.md`, reconciling
`docs/research/p1-glove-funnel-rebased-20261217.md` and
`docs/research/p1-virtual-cube-over-register-20261217.md`. TORQUE T-2026-12-15-2.

**Hypothesis under test:** one authoritative, append-addressed, replayable versioned
register suffices for zero-copy virtual relational bags, simultaneous borrowing, native
continuation and deterministic historical execution, with no second relational population.

**Verdict:** the hypothesis **survives for append-only histories** and is **falsified at
the first delete**. The live plane is overwritten in place on `delete_key`
(`lance-graph-intake/src/lib.rs:1257-1264`) and `advance_data(Vec::new())` leaves no
version-keyed record of the liveness change — so a replay at V_k after a later delete
cannot reconstruct Live_v. That liveness fact ("row r not live from V_k") is the **first
unavoidable physical recording**, and it is unavoidable because every other dependency of
R_v = f(DR_v, Register_v, Presence_v, Live_v, Binding_v) is already version-reconstructable
(DR tile logs append-only, `MapTable::map` executes at the frame's own version via
`FrameStore::issued`; presence append-only; methods behaviour-immutable), while liveness is
the sole in-place mutation in the register.

**Smallest missing connection (EXISTING-BUT-UNCONNECTED):** M1′ — a relation *declaration*
over an owner `LaneBinding` (binding, field_x, field_y) resolving membership through DR
under the owner's frame, refusing cube-local mutation. Today `Cube::new` consumes caller
tuples (`lance-graph-xlog/src/cube.rs:595-624`), which is what puts content authority in
the caller; `Rel.cols` is a resolved-position *cache* of an authoritative read, not a
second population. No unavoidable duplication exists on the read path.

**Also pinned:** coordinate-domain separation (dictionary codes ≠ positions, proven by
`CubeRefusal::Locate` failing closed); `Cube::rebase` × `LocalMap::extends` ×
`borrow_all_at` jointly admit domain growth exactly when ordinals never renumber and every
pre-append reference refuses; the simultaneous-borrowing chain
(`check_bound` → `borrow_all_present` / `borrow_all_at` / `borrow_all_selected_present_bound`)
is the EXO-496 precedent carried with zero per-occurrence persistent storage.

**P1 witness design (unbuilt):** V17 restriction → external composition → append/virtual
contribution → V18 admitted terminal → continued execution → V17 replay → deterministic
equality → cross-version refusals, with a disable control per authority that removes only
the external contribution (parity by independent re-derivation is NOT continuation —
EXO-555 thread, review binding e8737e59).
