# D-COGFLOW-0: register-contract compliance audit of the admitted view terminal

**Status:** v1, written on owner instruction (review of #2327, "Additional
instruction for Kimi"), against head `f865cd1e` (round-2 fixes included).
**Scope:** #2327 only. External Quack composition (P1) is not audited here.
**Method:** pinned-source reading, plus the executed controls listed in §7.
Every claim is graded VERIFIED-IN-CODE (path), MEASURED (test), or PROPOSED.

The audit question (owner): not merely whether `Cube::View` avoids
materialization, but **whether an admitted ClassMethod is actually realized
by the resident composition** — and where that guarantee does not exist,
whether it is an existing guarantee, a caller precondition, or UNBOUND.

## 1. §0 of the register contract, line by line

| §0 line | Verdict | Evidence |
|---|---|---|
| 1. `identity[index].key : .value` at one ordinal, with presence | **Conforms** | The fold reads both sides' degree lanes at the same position `p`: `bag_count` = two `GroupCount` programs then one checked `MulI64` over `self.n` positions (xlog `cube.rs:1273-1276`). Presence is the relations' live masks (`all_live` on fold; logged retire clears). |
| 2. One ordinal register before the last step; the join is the last step | **Conforms** | The view's join is never built as tuples: `Cube::bag_count` counts per-position degrees of both sides and multiplies pointwise. The only "join" is the multiply — the last step (VERIFIED-IN-CODE `cube.rs:1268-1277`; MEASURED `cube_counts.rs`). |
| 3. Lent in place; only returned cells materialized | **Conforms, with an honest caveat** | No Intake, RecordBatch, joined row array or secondary population is constructed; the admitted terminal delegates to `Cube::bag_count` (witness: admitted result ≡ direct `bag_count` on the same view, `exo547_native_precursor.rs`). Caveat (owner's point): not zero-allocation — native count vectors and mask-risc workspaces exist; admission itself allocates small descriptors (`scan_rels`). |
| 4. Owner-backed 512-byte SoA substrate | **Not exercised, by design** | The resident cube is the substrate owner here; no consumer `Vec` store is involved, so C9's interim-store question does not arise. This PR does **not** independently demonstrate the SoA ownership contract (C8/C9 remain where they were). |
| 5. Absence is one code | **Conforms (inherited)** | The fold reads the cube's resident lanes, whose absence semantics are the live/presence planes of the existing cube, unchanged by this PR. |

## 2. C5 and C6

- **C5 (coordinates bijective; relations are bags):** conforms. The terminal
  exists precisely to refuse folding when a relation's row order moved
  (`held_spaces` against `rel_space`; logged-edge control in the witness).
  Bag semantics are preserved by construction: the admitted method must be
  `Population::Bag`, and the fold is the bag count (`Σ left·right` per
  position), never a deduplicated set count. The packing limitation the
  reviewer flagged (generation · 2³² + log length) is now enforced at every
  mutation boundary (`CubeRefusal::SpaceExhausted`, `f865cd1e`): the domain
  the contract assumes is the domain the code refuses to leave.
- **C6 (join = aligned pass over shared coordinates; count is a fold):**
  conforms exactly. The composed view is an aligned pass over resident
  relations on shared coordinates; no per-row key reads, no key-set
  fallback, nothing built. EXO-140/EXO-327 (admission of `EqU32Via` /
  semijoin / gather shapes) are untouched and remain OPEN as before.

## 3. Against `LaneBinding::check_bound` + `borrow_all_at`, dimension by dimension

The reviewer's table was drawn at `80fc7974`. Two rows changed with the
round-2 fixes (`f865cd1e`); the table below is the current head.

| Authority dimension | `borrow_all_at` | `bag_count_view_admitted` at `f865cd1e` |
|---|---|---|
| Resident source ownership | Checked (`source_owns`) | **Checked** (`same_store` residency gate, D-LANESOCK; test: foreign store + own seal refused) |
| Caller's frame | Checked (`check_positions_frame`) | **Checked** (same call, reused unchanged) |
| Bound source's frame | Checked (`frames.check(&self.frame)`) | **Checked** (`frames.check(self.frame())`, the `CubeLanes::current` discipline; test: current caller seal + stale cube seal refused, disable-control red) |
| Coordinate space / row order | Checked (lane + `CoordSpace`) | **Checked** (`held_spaces` per scanned relation; packing domain enforced, no longer just a limitation) |
| Cube frame over tiles | (cube-side equivalent) | **Checked** (`check_frame(table)`, historical-readable by DR design) |
| DR class routing | Checked (`current_route`) | **Not applicable to a native fold** — the view composes resident relations, not routed classes. See §5: becomes a caller precondition where class applicability is *required by the caller*. |
| Registered class basis | Checked (digest compare) | **Checked for the method** (`admit` verifies the full reference chain); **not tied to the view's operands** — §4. |
| Field-to-lane mapping | Checked per field | **Not applicable / UNBOUND for operand correspondence** — §4. |
| Bound scope | **Checked** (`check_bound` → `admit_lane`, `LaneRefusal::Scope`, lane.rs:372-378 — a lane bound under a different scope is refused) | **Not applicable to a native fold** — the view composes no lanes, so there is no bound scope to check. Scope is distinct from authorization. |
| Authorization | Not checked by `borrow_all_at` either | **Caller-owned** (unchanged design decision; the borrow contract never checked authorization). |
| No intermediate tuple population | Yes | **Yes** (MEASURED, witness direct-`bag_count` comparison). |
| Allocation-free admission | Yes | **No** — small descriptor allocations (`scan_rels` collects rel ids). Named honestly; not a semantic gap. |

## 4. The consequential question: is the admitted method the one that runs?

**What the machinery establishes today (VERIFIED-IN-CODE):**

1. **Authenticity.** `BindStore::admit` (`dt64/lib.rs:1239-1270`) verifies
   the complete reference chain: class known → method known → signature
   revision → guard presence/witness (`GuardDropped` / `GuardAdded` /
   `GuardMismatch`) → binding digest → issuer (`ForeignStore`). A
   caller-built or drifted reference cannot reach the shape gate (witness
   controls: `ForeignStore`, `SignatureRevisionMismatch`).
2. **Well-formedness of the method within its own class basis — at
   register, before any reference exists.** `validate` + `insert`
   (`dt64/lib.rs:1369-1462`, `:886-904`) refuse: effects whose arity does
   not match the declared algebra (`ArityMismatch`), any field position of
   `on` / `reads` / `target` / `args` outside the basis
   (`FieldOutOfBasis`), guard lanes outside the basis
   (`GuardLaneOutOfBasis`), and — strongest — **dataflow violations**: a
   step may read only a declared read or an earlier step's write
   (`UndeclaredRead`). So "same word sequence, different operands" always
   remains a *well-formed* method of its class; the operands are not
   arbitrary.
3. **Shape.** `check_bag_count_shape`: `Population::Bag` plus the ordered
   words `GroupCount, GroupCount, MulI64` (controls: `NotBag`,
   wrong-step-as-known-word → `Shape`).

**What it does not establish — the named boundary:**

`admit` proves the method reference is genuine; `check_bag_count_shape`
proves the method's *shape class*. Neither proves the **supplied View
realizes that method**: the view's relations, join columns and restrictions
are chosen by the caller and are never compared against the method's `on` /
`reads` / effect operands. The guard is verified *as a reference* (witness
match at admission) but is **not executed** over the fold's input
population. A machine check of that correspondence would require naming the
view's columns in the class's field basis — i.e. a binding between
`Cube::View` operands and DT64 fields. Per the owner's constraint (no
second binding system, no forcing `View` through `borrow_all` / `CubeLanes`
/ `Intake`), this is **deliberately not introduced here**.

## 5. Disposition

**Established by mechanism (executed controls in §7):** view identity;
frame-store residency; caller-frame currency; cube-seal currency; cube
frame over tiles; per-relation row-order spaces; packing domain; method
authenticity; method well-formedness (register-time); shape; no evaluation
before an admission refusal (`CubeStats::programs` unchanged in every
refusal test); result identical to the plain terminal on the same view.

**Caller preconditions (now documented; not machine-checked):**

- **P1 — realization.** The caller composes the view that realizes the
  admitted method: relation choice, join columns, and restrictions
  correspond to the method's `on` / `reads` / effects. Two admitted
  methods with the same word sequence and different ordered operands are
  both accepted for the same view; distinguishing them is the caller's
  responsibility.
- **P2 — guard application.** A guarded method's guard must be reflected
  in the view the caller composes (e.g. as a restriction). Admission
  checks the guard witness, not its execution.
- **P3 — class applicability.** Where the caller requires the view's
  resident relations to be applicable to the method's class, that
  requirement is the caller's; the terminal authenticates the method, it
  does not route relations to classes.
- **P4 — authorization.** Caller-owned, as in the borrow contract. Scope
  is distinct from authorization: `borrow_all_at` does check the *bound
  scope* through `check_bound` → `admit_lane` (`LaneRefusal::Scope`); what
  neither contract checks is authorization, and that stays with the
  caller.

**UNBOUND (named explicitly; P1 follow-up territory, not #2327):**

- **U1 — operand/target correspondence** between the admitted method and
  the composed view. No mechanism; introducing one is a design decision
  (where view columns meet the class basis), not a bug fix.
- **U2 — guard execution** over the fold's input population.
- **U3 — the full replay triple** (data version × DR reference × BindStore
  version, C1's replay key) as a *kept* artifact for the derived count
  vector. Today the terminal re-derives under re-admission instead of
  keeping; that is consistent with the contract's "recompute or replay"
  rule, but nothing about the derived vector is kept or kept-checked.

**This PR does not claim P1 method applicability.** What it proves is the
admitted *terminal*: reference currency, structural applicability, method
authenticity and shape for the bag-count shape class over a resident
composed view.

## 6. The four discriminating negative controls — assessment and proposal

| Control (reviewer) | Behavior at `f865cd1e` | Disposition |
|---|---|---|
| Same admitted word sequence, different ordered operands | Accepted at the shape gate | P1 caller precondition. Any machine check needs view-to-basis naming (U1) = new machinery; **propose: do not implement in #2327**. |
| Same word sequence, different effect targets | Accepted (targets are basis-validated and dataflow-validated at register, but not compared to the view) | Same as above. Register-time `UndeclaredRead` already refuses *internally inconsistent* dataflow; the remaining gap is view correspondence only. |
| Guarded method whose guard was not applied to the view | Guard witness verified at admission; guard not executed | P2 caller precondition; U2 for a mechanism. |
| Method of an unrelated registered class | Authenticated and shape-checked; fold runs | P3 caller precondition. |

Proposal: keep these four as documented boundary conditions (this
document + the PR description). If the owner wants them *executable*, the
honest form is inverse boundary tests that assert the current acceptance
and name the precondition in the test — they would go red the day U1/U2
lands, marking the boundary's move. Not added unilaterally: codifying
accepted-gap behavior in the test suite is an owner decision.

## 7. Executed controls for this audit

- `cargo test -p lance-graph-xlog` — full suite green, including
  `tests/view_admission.rs` (foreign store + own seal; stale caller seal;
  current caller seal + stale cube seal; wrong-step bag; programs
  unchanged on every refusal) and `cube::space_packing_tests` (arithmetic
  boundary + refold refusal leaves state untouched + exact packing one
  below the boundary).
- Disable-control: with the cube-seal check removed, exactly the
  stale-cube-seal test goes red, all others green.
- Codegraph witness (`exo547_native_precursor.rs`): positive ≡ oracle over
  the full position domain ≡ direct `bag_count`; refusal controls per
  gate. Green.
- `cargo clippy -p lance-graph-xlog/-dt64/-codegraph --all-targets --
  -D warnings` clean; `cargo fmt` applied.

## 8. Verdict

| Principle | Assessment at `f865cd1e` |
|---|---|
| #2160 register execution shape | Conforms |
| Virtual bag / late materialization | Conforms (allocations named, not denied) |
| `borrow_all_at` reference currency | **Complete** for the dimensions that apply to a native fold (cube-seal row closed by round 2) |
| Full ClassMethod applicability | **Not established — named boundary (U1/U2), caller preconditions P1–P4 documented** |
| External P1 continuation | Not implemented (out of scope, as ordered) |

The boundary the owner asked for: **#2327 proves terminal admission, not
method realization.** The fold that runs is the resident cube's native
algebra over the caller's view; the admitted method authenticates and
shape-gates that run. Realization (U1), guard execution (U2) and kept
replay (U3) are the P1 seam — to be designed there, with Quack as the
external glove, not retrofitted into this PR.
