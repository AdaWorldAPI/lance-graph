# DT64 cross-basis reads: branch lenses and relation paths in one binding (v1)

**Status:** DESIGN, docs only, 2026-12-15. D-ids: D-DT64-XB-0 (this design), D-DT64-XB-1 (branch
lens allocation in the contract), D-DT64-XB-2 (branch basis in DT64), D-DT64-XB-3 (cross-basis touches on
`MethodBinding`), D-DT64-XB-4 (reverse trigger lookup), D-DT64-XB-5 (`ogar-rbac` masks by full classid),
D-DT64-XB-6 (OGAR converter resolves names through the consumer), D-DT64-XB-7 (odoo-rs consumes it). Nothing
is built before this merges.

**Anchors (owner decisions, cited, not re-opened):**
- EXO-619: a class whose admitted fields exceed one 256-position mask gets a **branch classid** per extra page.
  Masks and grants are keyed by the full classid, and `ogar-rbac`'s `field_mask_of` moves to it. A method whose
  fields span pages stays **one binding** on the base class, with an extra mask per branch.
- EXO-634: a read across a relation binds as **the own relation field plus the field on the other class**.
  Coarsening to the relation field is rejected, and so is a second binding on the comodel.
- Widening `WideFieldMask` past 256 positions stays ruled out (odoo-rs G2).

## 1. The need, measured (odoo-rs `main` `8d8a1f7`, OGAR `2727a5f`)

`account.move` has more admitted fields than one page holds. odoo-rs reads positions through
`CodebookPage` (odoo-rs #86): position `c` of page 1 is the admitted field at codebook code `c`. On that
basis the DT64 census registers 194 of 360 defs with crosswalk reads. Field reads after the crosswalk, per def:

| fields touched | defs |
| --- | ---: |
| page 1 only | 56 |
| page 2 only | 67 |
| both pages | 92 |
| none | 145 |

The refusals that remain are a page-2 field (42 depends paths, 7 onchange paths, 2 constrains paths, 101 reads)
and a relation path (11 depends paths, 2 reads). `_post` is refused first on `quick_edit_mode` (page 2), then
on `line_ids.matched_debit_ids` (a relation path). `state`, `name` and `move_type` are page-2 fields.

## 2. The contract today (VERIFIED-IN-CODE, lance-graph `c9c23c53a`, OGAR `2727a5f`)

- `MethodBinding` (`lance-graph-dt64/src/lib.rs:237`) has `on: WideFieldMask`, `reads: WideFieldMask` and
  `effects: Vec<Effect>`. Every position is a field of the binding's own class basis (`Effect::target: u8`,
  `Arg::Field(u8)`, `Arg::Present(u8)`).
- The basis of a classid is its concept half: `basis_key` / `basis_at` (`lib.rs:1337`, `:1354`) read
  `view.fields(view_class(class))`. A behaviour lens is the one exception: right half `0xF###`
  (`is_behaviour_lens`), read by its full classid through `ClassView::lens_fields` /
  `lens_fields_at` (which already take a `u32`).
- `validate` (`lib.rs:1412`) refuses every position of `on`, `reads`, `effects` and the guard lanes that is not
  below the basis's field count (`FieldOutOfBasis`, `GuardLaneOutOfBasis`). The dataflow check reads only `reads`.
- `Resolved::methods_on(field: u8)` (`lib.rs:738`) and `methods_touching(mask)` (`:806`) answer within one class.
  No lookup answers "which methods of other classes does a change to this field trigger".
- `MethodBinding` derives `Eq` and `Hash`; `BindStore::register` uses them for idempotency and refuses any other
  binding at the same classid (`BehaviourImmutable`, D5).
- `classid_app_prefix` (`lance-graph-contract/src/ogar_codebook.rs:566`) returns the whole right half. App
  prefixes in use are `0x0000..=0x000C`, with `0x00A0` reserved; behaviour arms are `0xF000..=0xFFFF`.
- `ogar-rbac`: `GrantSource::field_mask_of(role, concept: u16)` (`ogar-rbac/src/lib.rs:108`);
  `OgarRbac::field_mask` narrows a classid to its concept with `classid_canon_compat` (`:187`). Every classid
  carrying concept `0x0202` therefore gets one mask (the #71 aliasing witness).
- OGAR `dt64::BehaviourView` declares a behaviour's basis as the field basis of its left half `on: u16`
  (`ogar-action-handler/src/dt64.rs`). `ConvertRefusal::UnknownField` refuses any name not in that basis.
- `relation::relation_reach(source, rel: RelNo, …)` (`dt64/src/relation.rs`) reaches over a lent pair plane at
  run time. A binding has no way to name a relation.

## 3. Design

### D-DT64-XB-1: branch lens allocation (lance-graph-contract)

A **branch** of a base class is a classid with the same left half and a right half `0xBBAA`. `AA` is the
base class's app prefix byte and `BB` is the branch number, from `0x01` to `0xEF`. Branch `0x00` is the base
class itself, so a base classid needs no change. `0xF0..=0xFF` stays behaviour.

- `pub const BRANCH_FIRST: u8 = 0x01; pub const BRANCH_LAST: u8 = 0xEF;`
- `pub const fn branch_classid(base: u32, branch: u8) -> Option<u32>`: `None` for `branch` outside the range
  or for a `base` that is itself a branch or a behaviour lens.
- `pub const fn classid_branch(classid: u32) -> Option<(u8, u32)>`: the branch number and the base classid,
  `None` for a base class or a behaviour lens.
- `pub fn is_branch_lens(classid: u32) -> bool`, beside `is_behaviour_lens`.
- **Reserved (amended in #2410, Codex review):** a classid is a branch or a base only when it reads in
  the current canon-high order, by `classid_canon_compat`'s own test (canon half `>= 0x0100` and not `0x1000`).
  A pre-flip stored id (`0xAAAA_DDCC`) has a concept on the right and must never read as a branch. The right
  half `0x1000` (the retained V3 marker, `NodeGuid::CLASSID_FMA_V3` and its siblings) is branch `0x10` of a
  core-prefix class, and is never minted or classified as one.
- `classid_app_prefix` is **unchanged**. On a branch it returns `0xBBAA`, which `AppPrefix::from_prefix`
  answers with `None`. So an old caller handed a branch refuses rather than misreads. New code takes the app
  from `classid_branch(..).1`. Reading the low byte alone is rejected: `0xF801 & 0xFF` is OpenProject's prefix.
- OGAR mirrors the constants (`ogar_vocab`), pinned by a drift test like `app_prefixes_match_ogar_allocation_table`.

### D-DT64-XB-2: a branch basis is read by its full classid (DT64)

`basis_key` / `basis_at` treat a branch like a behaviour lens: its basis is `lens_fields(classid)` /
`lens_fields_at(classid, rev)`, refused as `UnknownLensBasis` when the view holds none. It never falls back to
the concept half, which would be page 1 again (the aliasing EXO-619 removes). A branch can be registered on its
own, which serves a class whose every method lives on one page. The decision below is what keeps spanning
methods on the base.

### D-DT64-XB-3: cross-basis touches on `MethodBinding` (DT64)

```rust
/// Where a touched field lives, relative to the binding's own class.
pub enum BasisPath {
    /// A branch of the binding's own class (EXO-619).
    Branch(u32),
    /// Across relations (EXO-634): each hop is a relation field of the basis it starts in,
    /// ending on `target`'s basis.
    Hops { hops: Vec<Hop>, target: u32 },
}
pub struct Hop { pub basis: u32, pub field: u8, pub rel: RelNo }
pub struct Touch { pub path: BasisPath, pub on: WideFieldMask, pub reads: WideFieldMask }

pub struct MethodBinding { /* … unchanged … */ pub touches: Vec<Touch> }
```

- `touches` is part of the binding, so `Eq` / `Hash` include it. Re-registering with other touches is
  `BehaviourImmutable`, which keeps D5. A side table outside the binding is rejected because it would let a
  binding change its triggers without changing its identity.
- `on` / `reads` of a `Touch` are positions of the path's final basis (the branch's, or `target`'s).
- A hop's `basis` is the binding's own classid or a branch of it for the first hop, and the previous hop's
  `target` after that. A relation field on page 2 is then `Hop { basis: branch, … }`. `rel` is the consumer's
  `RelNo` for that relation, the one `relation_reach` follows at run time. DT64 cannot check that the field is a
  relation; it checks the position and keeps `rel` (open point O1).
- `validate` reads each path's final basis through `basis_at` and refuses a position outside it as
  `FieldOutOfBasis` naming that basis. A first hop that does not start on the class or one of its branches is
  `ForeignHopStart`. A `Branch` of another class is `ForeignBranch`.
- Effects stay on the own basis: `Effect` and `Arg` are unchanged, and `touches` declare triggers and reads
  only. A DO step that computes from a field on another basis is out of scope (O2). The census converter
  produces no effects today.
- `footprint()` stays own-basis. `touch_footprint(basis)` gives a touch's footprint over one basis, so an
  RBAC mask on a branch meets a method's branch reads.
- Migration: every `MethodBinding { .. }` literal gains `touches: Vec::new()`. About 20 sites in lance-graph
  (dt64, xlog, quack-boundary-lab, foundry-parity-lab, hidden-state-twins-probe, math-polyfill-probe, vrl
  tests), plus OGAR `ogar-action-handler`. This is a mechanical edit; behaviour is unchanged for a binding with
  no touches.

### D-DT64-XB-4: reverse trigger lookup (DT64)

`BindStore::methods_triggered_by(basis: u32, field: u8) -> impl Iterator<Item = (u32, &MethodBinding)>`
answers every registered method, in any class, whose own `on` (when `basis` is its class) or a touch's `on`
(when the touch's final basis is `basis`) contains `field`. This is the lookup an LG-flow trigger table
needs: a change to `account.move.line.balance` finds `account.move._compute_amount`. It is built at
registration as an index keyed by `(basis, field)`; it holds classids and method ids, never copies of a
binding.

### D-DT64-XB-5: masks keyed by the full classid (ogar-rbac)

`GrantSource` gains `fn field_mask_for(&self, role, class: u32) -> Option<WideFieldMask>`. Its default answers
`field_mask_of(role, concept)` for a base classid and `None` for a branch. So an existing implementer keeps its
behaviour on page 1 and grants nothing on page 2 until it says so. `OgarRbac::field_mask` calls
`field_mask_for` with the full classid. The #71 probe in odoo-rs then flips to assert independence. Grants
(`ClassGrant`) stay keyed by concept: page 2 is the same business object, so whether a role may read the
document is one answer, and only which fields it sees differs per page (open point O4 if that is not enough).

### D-DT64-XB-6: the converter resolves names through the consumer (OGAR)

`ogar_action_handler::dt64` gains a `BasisResolver` the consumer supplies:
`fn resolve(&self, on: u16, name: &str) -> Option<Resolved>` where `Resolved` is `Own(u8)`,
`Branch { classid, position }` or `Hops { path, position }`. The current lookup by index in the left half's
basis becomes the default resolver, so consumers that do not supply one are unchanged. `method_of` groups a
def's `reads` and trigger paths by resolved basis into `on` / `reads` and `touches`. A name the resolver does
not place is still `UnknownField` with its role. `BehaviourView` also declares every branch a behaviour
touches.

### D-DT64-XB-7: odoo-rs consumes it

- A `CodebookPage` for page 2 under `0x0202_0102`, answered through `lens_fields`.
- A resolver that places a name by its codebook page, and a dotted name by its relation field (from the ore's
  `relation_kind` / `target` facts) plus the comodel's page. `account.move.line` gets its own `CodebookPage`
  (codebook group `account_move_line.field`, 96 positions).
- The census is re-measured.
  - **Falsifiable expectation:** the "a field on another page" buckets go to zero; the relation-path buckets go
    to zero for single-hop paths whose comodel field is positioned.
  - What remains is named: multi-hop paths through unharvested comodels, and names nothing places.
  - `_post` and `_compute_amount` either register or are refused on a named comodel gap.
- The kiosk renders page-2 form fields through the branch grant. Its ledger's 42 `Unbound` entries move to
  visible or denied.

## 4. Tests (each must be able to fail and to stay silent)

- XB-1: `branch_classid(0x0202_0002, 1) == Some(0x0202_0102)`; a behaviour lens and branch `0xF0` are refused;
  `AppPrefix::from_prefix(classid_app_prefix(branch))` is `None` (the old path refuses).
- XB-2: a branch with no `lens_fields` is `UnknownLensBasis`, never page 1's basis; two branches of one class
  read different bases.
- XB-3:
  - position 5 on the branch and position 5 on the base are different fields, and an RBAC mask on one does not
    meet a touch on the other;
  - a touch position past the branch basis is refused;
  - a binding with a different touch is `BehaviourImmutable`;
  - a binding with no touches registers exactly as before (the whole existing suite unchanged).
- XB-4: a change to the comodel field finds the base-class method. A change to a different comodel field finds
  nothing (the silent case). A method with no touches is found only through its own class.
- XB-5:
  - page-1 and page-2 masks of one role differ (the #71 probe flips);
  - an implementer without `field_mask_for` grants nothing on page 2.
- XB-6: the default resolver reproduces today's census byte-for-byte; a resolver that places nothing reproduces
  today's refusals.
- XB-7: the odoo-rs census pins move as stated in §3, each move explained in the commit.

## 5. Open points

- **O1:** DT64 cannot verify that a hop's field is a relation. The consumer's claim (`rel: RelNo`) is kept, not
  checked. A `ClassView` relation kind would let it be checked.
- **O2:** effects that read a field on another basis (`Arg::Touch(index, position)`?). Not needed by any
  census def today.
- **O3:** more than one branch per class. The allocation allows 239; nothing in odoo-rs needs a second.
- **O4:** whether a grant (not only a mask) must ever differ per page.
- **O5:** multi-hop paths (`line_ids.matched_debit_ids.debit_move_id.move_id.…`) need every comodel on the path
  harvested; odoo-rs has `account.move.line` only.

## 6. Order

XB-1 (contract) → XB-2 + XB-3 + XB-4 (dt64, one PR, with the literal migration) → XB-5 (ogar-rbac) and XB-6
(OGAR converter) → XB-7 (odoo-rs). Each step leaves every existing test green, because the default for a binding
or resolver without the new parts is today's behaviour.
