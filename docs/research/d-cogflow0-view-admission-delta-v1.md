# D-COGFLOW-0 — View-facing admission as a generalization of the existing borrow contract

**Status:** PROPOSAL / ANALYSIS (docs only, no code changes in this PR).
**Date:** 2026-12-08. **Base:** `main @ b57f885` (incl. #2322, #2323).
**Precedents:** #2153 (by-reference reads), #2160 (`LaneBinding::borrow_all_at`),
#2178 (`Table::witness` / external VRL participation), #2179
(`check_positions_frame`), D-XLOG-W7-2 (`xlog/src/cube/lend.rs`).

## 1. The question

The composed `Cube::View` continuation (certified restriction → external
composition → internal terminal fold, witness in #2324) needs an admission
path: a way for a driver to hand the *same* resident View back to the owner
and have the owner fold it, gated by the existing authority checks, without
materializing rows, converting to `Intake`, or inventing a registry/token.

The claim of this document: **the borrow law already exists.** What is
missing is only a view-facing admission surface that composes four existing
contracts. The delta is two small functions in `lance-graph-xlog` and a
test-only witness extension in `lance-graph-codegraph`.

## 2. What exists, exactly

### 2.1 The admission-then-borrow law — `LaneBinding` (dt64/src/lane.rs)

`LaneBinding::check(store, view, frames, source)` runs **once**, covering
every bound lane: frame, route, basis, mapping, scope, row order. Doc
(lane.rs:655-668): *"any refusal (frame, route, basis, mapping, scope, row
order) is returned before a single lane is borrowed."* Then `borrow_all` /
`borrow_all_present` lend by reference — nothing allocated, O(N) not O(N²).

`borrow_all_at(store, frames, source, positions, under)` (lane.rs:857-877)
admits **caller-held positions** only while `under` — the frame they were
resolved under — is current: `check_positions_frame` refuses with
`LaneRefusal::Frame` *before* any borrow. Positions are handed back *as
given*: order and repeats preserved. This is the closest existing shape to
continuation resumption.

**Named boundary (owner ruling, preserved here):** `borrow_all_at` does NOT
check authorization. It establishes neither that each position is a lane row
nor authorization. The same boundary must hold for the view-facing
admission: frame/space/identity checks are the borrow half; EPI5 declaration
basis and `MethodBinding` remain separate, lawful obligations of the caller.

There is even a disable-control convention: `cfg!(feature =
"disable-borrow-all-at-frame")` gates the frame half so the negative arm can
be falsified.

### 2.2 The cube-side lane socket — `CubeLanes` (xlog/src/cube/lend.rs)

```rust
pub struct CubeLanes<'a> { cube: &'a Cube, table: &'a MapTable, rel: RelId,
    class: u32, predicates: [&'a str; 2], scope: Scope }
```

`CubeLanes` implements `LaneSource` + `PresenceSource` over one **base
relation**: field x = column 0, field y = column 1, presence = the
relation's live plane. "The socket owns nothing" (module doc, lend.rs:9-11).
`space()` (lend.rs:60-71) names the row order as `(cube·rel, generation·Δ)`:
it moves with every logged edge and every refold, so a binding made before
one is refused after it **even when the map-table frame did not advance** —
and two cubes over one table never share a space.

`quack-boundary-lab::admitted` shows the assembled pattern: check binding
fields against program fields, check program frame against the source's
`FrameStore`, execute through mask-risc, refuse with
`{Binding, Program, Operands, Blocked, Plane, Exec}`.

### 2.3 The owner boundary — `Table::witness()` (#2178)

```rust
pub struct TableWitness<'t> { pub binding: &'t LaneBinding,
    pub store: &'t BindStore, pub view: &'t IntakeView,
    pub frames: &'t FrameStore, pub source: &'t Owner }
```

VRL participates over the resident table without becoming its owner. This is
the owner-mediated shape the P1 driver seam needs — no second ownership, no
copy.

### 2.4 The method admission — `bag_count_admitted` (xlog/src/lib.rs:384)

Admission = `MethodBinding` shape: `Population::Bag` (`NotBag`) + ordered
steps `[GroupCount, GroupCount, MulI64]` (`Shape`), plus the intake's frame
re-check. The shape half is **intake-independent**; only the second half
(the `Intake` fold) is population-specific.

## 3. Why `CubeLanes` cannot lend a View directly

`LaneSource::borrow` must return `LaneRef<'s>` — a reference to a stored,
contiguous `&[u32]` column. A restricted/joined View's columns are **not
stored lanes**: restriction masks counts at coordinates, join pairs two
sides' programs; both exist only as `Node`s evaluated by the terminals
(`support` / `bag_count` / `join_size`). Lending a virtual column by
reference would require evaluating it into a buffer — that is exactly the
materialization the continuation must avoid, and it would copy the
population at the consumer boundary.

So the generalization is **not** "make views fit `borrow_all_at`" (that
would mean converting the view into positions/rows/Intake — forbidden).
It is: keep the View virtual, keep the existing terminal evaluation, and
add the **check block** that `LaneBinding::check` already defines in law:
identity → currency → authority shape, all before the fold.

## 4. The four modes, mapped

| Mode | Existing contract | State |
|---|---|---|
| borrow resident lanes | `CubeLanes` + `LaneBinding::borrow_all[_present]` | done (#2153, W7-2) |
| borrow at caller-held positions | `borrow_all_at` + `check_positions_frame` | done (#2160, #2179) |
| compose a virtual View | `Cube::scan/bind/restrict/join` | done; composition runs nothing |
| **admitted execution over a composed View** | terminals exist (`bag_count`…), MethodBinding shape exists | **the gap**: no view-facing admission that binds them |

## 5. The minimal delta (source-backed)

### 5.1 `lance-graph-xlog/src/lib.rs` — extract the shape check (~10 lines moved)

```rust
/// The MethodBinding shape this terminal family admits: bag population,
/// ordered steps [GroupCount, GroupCount, MulI64].
pub fn check_bag_count_shape(
    method: &MethodBinding,
    words: impl Fn(AlgebraRef) -> Option<Word>,
) -> Result<(), BoundRefusal> { /* today's body, unchanged */ }
```

`bag_count_admitted` calls it; behavior unchanged. This is the reuse of
2.4's first half with zero semantic drift.

### 5.2 `lance-graph-xlog/src/cube/` — one admitted view terminal (~35 lines)

```rust
impl Cube {
    /// Fold a composed View under an admitted method, with the
    /// LaneBinding::check discipline: EVERY refusal (identity, currency,
    /// authority shape) before ANY evaluation. Nothing is materialized.
    pub fn bag_count_view_admitted(
        &self,
        method: &MethodBinding,
        words: impl Fn(AlgebraRef) -> Option<Word>,
        table: &MapTable,
        view: View,
    ) -> Result<Vec<i64>, ViewFoldRefusal> {
        // 1. identity: the view names THIS cube (ForeignView otherwise)
        self.node(view)?;
        // 2. currency: frame (check_frame) + row order (space of the view's
        //    underlying rels: base_generation + delta_len, per CubeLanes::space)
        self.check_frame(table)?;
        Self::check_view_space(view)?;          // new, mirrors check_positions_frame
        // 3. authority shape: the same MethodBinding admission as Intake
        check_bag_count_shape(method, words)?;  // ViewFoldRefusal::Shape
        // then the EXISTING terminal — same evaluation, no copy
        self.bag_count(table, view).map_err(ViewFoldRefusal::Cube)
    }
}
```

`check_view_space` reuses the `CubeLanes::space()` formula over the view's
underlying relation set, refusing on logged-edge/refold drift that the frame
did not catch — the exact hole the owner identified. `ViewFoldRefusal`
variants: `ForeignView`, `Frame`, `Space`, `Shape`, `Cube` — one per check,
mirroring `Refused::{Binding, Program, …}`.

**Authorization boundary, stated not bridged (owner ruling):** this
function does not read EPI5 declarations. The EPI5 basis (declarations,
class, rail, lane, required) is the caller's lawful obligation — exactly as
`borrow_all_at` leaves authorization to its caller. The codegraph witness
below shows the two obligations composed correctly.

### 5.3 `lance-graph-codegraph` — witness extension (test-only, crate-internal)

Extend the internal #2324 witness to fold the SAME composed View through
`bag_count_view_admitted` with a fixture-built `MethodBinding`:

- admitted fold == native fold == independent oracle (29 = 29 = 29);
- shape mismatch (one wrong step) refuses before evaluation;
- view from another cube refuses (`ForeignView`);
- logged-edge drift between composition and fold refuses (`Space`);
- certificate basis and UNBOUND controls unchanged.

No public codegraph API; the driver double in the test holds the View plus
its `Frame`, exactly the `borrow_all_at(positions, under)` shape.

## 6. What this is not

- No registry, no `Role::View`, no envelope/token, no `Intake`
  reconstruction, no `ExternalSet` filter, no `SetRef`, no public
  `precursor_fold`-style helper (review finding 1 stands).
- No authorization invention: `CubeLanes::space()` replaces neither the
  EPI5 declaration basis nor the `MethodBinding`.
- No distributed execution; same-process, owner-mediated, as scoped.
- #2160 semantics preserved: bag multiplicity, presence, original reference
  identity, order and repeats as given.

## 7. Open decision for the owner

Whether `check_view_space` belongs in xlog (cube-side, as sketched) or as a
`check_bound`-style shared helper in dt64 (#2179's direction) is a
placement call, not a semantics call — the checks are identical either way.
