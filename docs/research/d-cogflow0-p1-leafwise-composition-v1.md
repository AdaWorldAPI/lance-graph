# D-COGFLOW-0 P1 — leaf-wise lawful composition of ClassMethod realization over a virtual Cube bag

**Status:** HYPOTHESIS — research and design only. No implementation without Jan's approval.
**Pin:** AdaWorldAPI/lance-graph `main @ b5cf25d` (post-#2328). All `cube.rs` lines cited are below 1874 and identical at `798ef513`.
**Coordination:** Linear EXO-555 (HANDOFF 1 `182841e5`, HANDOFF 2 `60df781a`, HANDOFF 3 `167e06e3`; Kimi Code REVIEWs `46a110e5` and `437f328b`).
**Grades:** OBSERVED (read in source at the pin), INFERRED, PROPOSED, OPEN.
**Classes:** N = existing native capability; NC = existing capability not yet composed; C = caller-owned precondition; M = genuinely missing; REFUSE = lawfully refused by design.

## 0. Question

Can DT64 ClassMethod semantics, DR reference authority and the cube's native virtual composition be brought together through lawful composition, without a new binding abstraction?

Answer: yes, as a hypothesis, under three conditions.

- U1 is order-anchored.
- Guards follow a guard-class table with named refusals.
- U3 is split into four concerns.

The hypothesis survived two independent counter-reviews (Kimi Code). It is not yet established by executable witnesses.

## 1. Constraints

- **EXO-469** (DECISION, 2026-11-26): `lance-graph-mailbox-lanes` is retired. DT64 lanes are keyed by field position, never by string.
  - At the pin this is decided but not executed.
  - `LaneSource::lane_of` still takes `basis: &FieldRef` (`crates/lance-graph-dt64/src/lane.rs:60-67`).
  - `LaneBinding.refs: Vec<FieldRef>` (`crates/lance-graph-dt64/src/lane.rs:272`).
  - `CubeLanes::lane_of` matches `predicate_iri` strings (`crates/lance-graph-xlog/src/cube/lend.rs:90-93`).
  - mailbox-lanes `act_in` / `when` are a PRECEDENT, never a target. No port, no adapter, no `Cube::View` as `LaneSource`.
- **EXO-332:** three constructors: `identity[index].key`, `identity[index].value`, `identity[key].value`. The register is ordinal (lanes of one `borrow_all` read at one position). The join is the last step.
- **EXO-496** (S6 hand-back): `CubeLanes` is `LaneSource` + `PresenceSource`.
  - A called method with no WHEN over a cube relation's lent lanes exists in `crates/lance-graph-xlog/tests/support/method.rs`. The chain is prepare, `bind_lanes`, `borrow_all_present`, `FieldLanes`, R2IL run.
  - It is test support only. Edges 1–7 are open: edge 1 is the crate API, edge 3 is the live plane not applied, edge 5 is string predicates.
- No new registry, carrier, IR, executor, schema store, versioning ledger or ThoughtCtx.

## 2. Trace of the single-source precedent (OBSERVED)

**(a) Operand identity and order.**

- `MethodBinding.reads` / `on` are a `WideFieldMask` over the class basis. `Effect.args` is `Arg::Field(u8)` (`crates/lance-graph-dt64/src/lib.rs:153-265`).
- `admit` checks the reference chain, including the basis digest (`crates/lance-graph-dt64/src/lib.rs:1239-1271`).
- `bind_lanes` walks fields ascending and pairs each with `lane_of` (`crates/lance-graph-dt64/src/lane.rs:306-319`).
- `borrow_all*` yield `(field, lane)` tagged pairs (`crates/lance-graph-dt64/src/lane.rs:912-961`).
- R2IL `FieldLanes` is assembled by the caller from those tags (`crates/lance-graph-xlog/tests/support/method.rs:253-263`).
- Class: N. `FieldLanes` assembly is C (mechanical).

**(b) Lane source admission.**

- `bind_lanes` (`crates/lance-graph-dt64/src/lane.rs:284-333`) runs `source_owns`, `frames.check`, route at `RouteAt` and current version, `resolve`, `lane_of` per field, and `admit_lane` (`CoordSpace` == selection, scope ==).
- `check_bound` (`crates/lance-graph-dt64/src/lane.rs:718-748`), without a view, includes rev and basis digest.
- `borrow_all_at` (`crates/lance-graph-dt64/src/lane.rs:857-874`) adds positions resolved under the current frame.
- Class: N.

**(c) Guard to executable restriction** (`crates/lance-graph-mailbox-lanes/src/when.rs:155-246`).

- `lower_set(guard.expr, logic)` gives a `SetFilter`.
- Planes are refused. Three-valued guards are refused (`ValidityUnstated`, `:171-173`).
- `bind_lanes` runs over exactly the guard's fields.
- `set.two_valued(set.lanes())` gives a Quack `Filter` (`:212`).
- `lower(Query{filter, Agg::Rows})` goes through mask-risc to a `Fired` mask over the same publication.
- The mechanism is Quack + DT64 + mask-risc. Nothing in it is mailbox-specific.
- Class: N as mechanism. The precedent sits in a retired crate.

**(d) `borrow_all` / register-contract guarantees** (`crates/lance-graph-dt64/src/lane.rs:641-874`).

- One check covers every lent lane (same frame, `CoordSpace`, scope).
- Presence is the lane's own plane.
- `identity[index].value` is `borrow_all_at` at caller-held positions under the current frame.
- Law lanes satisfy `value[i] = law(key[i])` at the key position, sharing its presence (`:766-827`).
- Not established by design: position in bounds; authorization (scope equality is consistency, not a grant, `crates/lance-graph-dt64/src/lane.rs:516-519`); history (current frame only).

**R2IL.** `run_gated` does not check that the gate plane bits are the guard's rows (`crates/lance-graph-r2il/src/binding.rs:505-513`). This is C on R2IL.

## 3. What survives across several resident relations

Each scan leaf is one relation. `CubeLanes` lends it with `CoordSpace = cube.rel_space(rel)` (`crates/lance-graph-xlog/src/cube/lend.rs:60-62`; `crates/lance-graph-xlog/src/cube.rs:1332-1342`). The population packs cube id + rel. The coordinates pack base_generation + delta_len.

| Property across leaves | Survives? | Evidence |
|---|---|---|
| One frame store / owner | Yes | Every `CubeLanes` over one cube returns the `MapTable`'s frames (`crates/lance-graph-xlog/src/cube/lend.rs:111-113`). |
| Route, rev, basis digest | Yes (per class) | |
| Ordinal register across relations | NO, by law | Two row orders; `admit_lane` refuses (`LaneRefusal::CoordinateSpace`, `crates/lance-graph-dt64/src/lane.rs:365-371`). This is EXO-332 enforced, not a gap. |
| Shared coordinate after per-side folds | Yes | Per-side degree vectors are indexed by local position `p` of the shared DR map under `check_frame(table)` (`crates/lance-graph-xlog/src/cube.rs:1276-1285`). The join is the product over `p`. |
| Presence | Per relation | `run_lanes(r.n, &r.live, …)` (`crates/lance-graph-xlog/src/cube.rs:1082-1089`). |

Hypothesis: one DT64 binding per leaf. Operands and guards are realized inside each leaf's register. The cube's degree product is the join. A composed View needs no `LaneSource` of its own.

## 4. U1 — operand identity vs relation identity

**Self-join counterexample** (found independently by Claude Code and Kimi Code).

- Both leaves of edge ⋈ edge have the same `rel_space`. If `lcol == rcol`, the `LaneAddr {space, lane}` is bit-identical for the two leaves.
- `sides()` (`crates/lance-graph-xlog/src/cube.rs:906-921`) does not refuse `left.rel == right.rel`.
- `scan_rels` dedups (`crates/lance-graph-xlog/src/cube.rs:1345-1359`) and `held_spaces` has one entry per relation. That is sufficient for currency and insufficient for occurrence identity.
- Space + column is NOT an identity test (retracted).

**Existing composition identities.**

- `View{cube,node}`: scan pushes a fresh node per occurrence (`crates/lance-graph-xlog/src/cube.rs:784-789`).
- `Node::Join{left,lcol,right,rcol}` fixes side order (`crates/lance-graph-xlog/src/cube.rs:239-265`).
- Body `Atom{rel, vars:[u8;2]}` (`crates/lance-graph-xlog/src/cube/body.rs:50-53`) is the only occurrence-with-roles identity, under distinct-witness semantics, not bags.

**Today.** `check_bag_count_shape` checks only the word sequence `[GroupCount, GroupCount, MulI64]` (`crates/lance-graph-xlog/src/lib.rs:393-409`). It checks no args, no targets and no order. The word reading itself is caller-supplied (`words` closure, MISSING-1, `crates/lance-graph-xlog/src/lib.rs:351-361`).

**H-U1** (PROPOSED, order-anchored, Kimi concurs). Correspondence is anchored on order, not space.

- Zip effects with the View's sides in Join order:
  - `effect[0].args == [Field(fL)]`
  - `effect[1].args == [Field(fR)]`
  - `effect[2].args == [Field(effect[0].target), Field(effect[1].target)]`, in that order
- Targets are distinct and not read fields.
- Per leaf, the leaf's `LaneBinding` must contain the field, and `binding.addr(f)` must equal `(rel_space(side.rel), lane == side's join column)`.
- Space and lane are CONSISTENCY checks, not identity.

**Residual (OPEN, stated for Jan/Kimi).**

- The assignment of a supplied `LaneBinding` to a Join side is caller-owned (C).
- For a self-join with `lcol == rcol`, the two bindings are indistinguishable by address. A swap is caught only when the method's field roles disagree with the bindings' bound fields.
- No native identity ties a View leaf node to class field roles.
- This document does not propose a representation for it.
- Kimi's alternative disposition: refuse self-join views with a named refusal until pinned.

**Controls (designed, not run).**

- U1-a: self-join, left restricted, method step 0 reads the right occurrence's field. Expected: refuse. Disable: compare only space + column; this wrongly accepts.
- U1-b: `effect[2].args` swapped. Expected: refuse. Order is the contract, though Mul commutes.
- U1-c: two cubes over one `MapTable`. A binding from cube A is refused against cube B's View (population differs).
- D3: a two-leaf class basis (one class basis covering both sides' fields, one `bind_lanes` per leaf) is unexercised. U1-a/b/c are its first falsifiers.

## 5. U2 — lawful guard pushdown by guard class

All rows are PROPOSED unless marked.

| Guard class | Disposition | Realization / reason |
|---|---|---|
| Relation-local two-valued | First supported class | `lower_set` → `SetFilter::two_valued(cols = binding.addr(f).lane)` (`crates/lance-graph-quack/src/set.rs:153`) → `Filter::and(side_filter, guard)` (`crates/lance-graph-quack/src/lib.rs:425`) inside that leaf's `program_degrees` (`crates/lance-graph-xlog/src/cube.rs:1243-1260`). |
| Disjunction inside one leaf | Relation-local | One `Filter`; as above. |
| Separable conjunction `g_L ∧ g_R` | Second class; needs its own witness | Each conjunct goes into its own leaf. Kimi verified multiplicity under join-column restrict: `degrees` (`crates/lance-graph-xlog/src/cube.rs:1162-1178`) masks counts at coordinate `p` after counting; the guard filters rows before counting; they commute, and surviving duplicate rows keep their contribution. |
| Cross-relation predicate | REFUSE | Join is last (EXO-332). |
| Disjunction across leaves | REFUSE | Not separable. |
| Three-valued (K3/UNKNOWN) | REFUSE until witnessed | `SetFilter::where_true(lanes, nullable)` (`crates/lance-graph-quack/src/set.rs:163`) exists. UNKNOWN must not fire and NOT(UNKNOWN) stays UNKNOWN. The precedent refuses (`crates/lance-graph-mailbox-lanes/src/when.rs:171-173`). Prior art to read: EXO-495. |
| Guard + free-column restrict | REFUSE, structural (Kimi) | `restricted_degrees` (`crates/lance-graph-xlog/src/cube.rs:1181-1241`) sums an aggregated multiplicity matrix `M(p,f)` over live rows; per-row information no longer exists. |

`Filter::and` in a leaf program may realize the first class. It does not prove universal guard realization. Unsupported shapes are refused by name. There is no fallback executor and no materialized gate population.

Running the guard inside the same program under the same frame check also removes the separately issued gate plane (EXO-503 O1; EXO-496 edge 3) for this path.

Kimi's pinned conditions:

- The guard may name only fields the leaf lends (`lane_of` None gives `bind_lanes` Unbound).
- Two-valued, non-plane guards only.
- `Cube::filter` None (unmapped bind) still skips soundly.

**M (genuinely missing).** The cube's per-side program filter is private and fixed: `Side{rel,bound,only}` (`crates/lance-graph-xlog/src/cube.rs:450-456`) and `Cube::filter(side)` (`crates/lance-graph-xlog/src/cube.rs:1109-1115`) admit only a bound Eq and the live plane. There is no operand to conjoin a guard.

## 6. U3 — four concerns, owned separately

Correction: `FrameRevisions` is not `CoordSpace`. `Receipt.frame = frames.revisions()` (`crates/lance-graph-r2il/src/binding.rs:250`, `:755`) is store-level. `rel_space` moves with every logged edge and refold without a frame advance (`crates/lance-graph-xlog/src/cube.rs:1324-1331`, doc). That is why #2327 added `held_spaces` (`crates/lance-graph-xlog/src/cube.rs:1428-1440`, `ViewFoldRefusal::Space`).

| Concern | Class | Scope | Evidence and notes |
|---|---|---|---|
| Resident reference currency | N | P1 | `LaneBinding::check_bound` (`crates/lance-graph-dt64/src/lane.rs:718-748`) including lane space; `held_spaces` vs `rel_space` for the View (`crates/lance-graph-xlog/src/cube.rs:1428-1440`). |
| Resident derived-result reuse | NC / OPEN | P1 | Key components exist: `MethodRef` stamp digest, `FrameRevisions`, per-relation `CoordSpace`, View node, `SetIds`. Sets appear append-only; the only write site is `add_set`/`push` (`crates/lance-graph-xlog/src/cube.rs:629-635`), searched in `cube.rs` only. `MapTable::keep` keys by frame (`crates/lance-graph-dt64/src/dr.rs:1140-1192`), which misses relation drift; a kept `LaneBinding` re-checks its space. No existing composition keeps a derived vector with its spaces. Kimi: composing the reuse KEY is P1. An actual memoizing store is a new stateful artifact: DECISION NEEDED (Jan). |
| Historical replay | M or out of P1 scope | DECISION NEEDED (Jan) | `check_bound` and `borrow_all_at` admit the current frame only (`crates/lance-graph-dt64/src/lane.rs:520-522`, `:845-849`). The cube folds over current lanes. No past-version lane reader found (to re-verify). Resident replay validity is NOT delegated to EXO-552. |
| Restart durability | M | EXO-552 only | Kept log is in memory (`crates/lance-graph-dt64/src/dr.rs:880`); `MethodRef` issuer is `Weak`; persistence/recovery. |

## 7. Minimal proposal

PROPOSED. Requires Jan's approval. Reuses existing types only.

Two composition points inside `lance-graph-xlog`, plus the already-decided EXO-469 positional key:

- **P-1 (U1).** The admitted view terminal additionally takes the leaves' existing `LaneBinding`s (one per Join side, in side order) as the source of operand correspondence. Today it has none: the caller `words` closure supplies only the word reading, and the shape check reads no args. P-1 checks H-U1 (order-anchored zip, args, targets, consistency of addr with the side's relation and join column) after `store.admit` and before evaluation. The word reading (MISSING-1) remains a separate open item. Do not invent a word table.
- **P-2 (U2).** An optional per-side guard operand on the per-side degree programs, accepted only for the supported guard classes, conjoined with `Filter::and` into the existing `Query`. Every other class is refused by a named `ViewFoldRefusal` / `CubeRefusal` variant.

No new type is introduced beyond refusal variants. Exact signatures are left to the implementation PR after approval. The semantic contract is fixed here.

Explicit owner decisions surfaced, not settled:

- K2: crate API for the prepared method (EXO-496 edge 1).
- Reuse store scope.
- Historical replay scope.
- Self-join disposition (accept with order anchoring vs refuse by name).

## 8. Negative controls

Designed, not run. Each has a disable run.

| Control | Case | Expected |
|---|---|---|
| U1-a | Self-join, as §4 | Refuse |
| U1-b | `effect[2].args` swapped, as §4 | Refuse |
| U1-c | Two cubes over one `MapTable`, as §4 | Refuse |
| U2-a | Cross-relation guard | Refused by name |
| U2-b | Disjunction across leaves | Refused |
| U2-c | Three-valued guard | Refused |
| U2-d | Guard + free-column restrict | Refused |
| U2-e | Relation-local guard | Count equals an independent edge-walk oracle. Disable (drop the conjunct): wrong count. |
| U2-f | Duplicate rows | Bag multiplicity preserved under guard + join-column restrict, vs oracle |
| U3-a | Logged edge after composition | `ViewFoldRefusal::Space` (already pinned by #2327; regression only) |
| U3-b | Binding kept under frame F; relation drifts without frame advance | Reuse refused |

Carried from the #2327 audit, still currently accepted: same words with different operands; different targets; unapplied guard; unrelated class.

## 9. Audit addendum

Proposal, not applied here. Kimi's proposal: add one line to `docs/research/d-cogflow0-register-contract-audit-v1.md` naming mailbox-lanes `act_in` / `when` as the existing single-source realization of U1/U2, and EXO-469's retirement of it: "UNBOUND on the audited terminal, not absent in the architecture". To be folded into the next audit-touching PR.

## 10. Open

- Self-join leaf-to-field-role identity.
- D3 two-leaf class basis.
- MISSING-1 word reading.
- EXO-469 execution order.
- K2.
- Reuse store.
- Historical replay.
- EXO-495 three-valued WHEN.
