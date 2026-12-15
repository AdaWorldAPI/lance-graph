# Finding: mapping `Prepared::infer` onto the DR `borrow_all` execution contract

**Date:** 2026-12-15 · **Status:** OPEN — mapping only; no implementation authorised · **Crates:** `lance-graph-tflite` (lab), `lance-graph-dt64`, `lance-graph-r2il`, `lance-graph-contract` · **Coordination:** Linear EXO-640, EXO-152 (D-NAM capstone, D-NAM-4). **Companion:** `2026-12-15-tflite-prepared-infer-allocation.md` (the allocation measurement; its figures are the falsifier of convergence).

> ⊘ **Under reconciliation (operator, 2026-12-15).** The G1–G5 framing below starts from the wrong ownership premise. G1 is not authorised as "DR lends writable tensor destinations": DR routes, DT interprets, Quack / mask-RISC / ndarray execute, and the source owns values. mask-risc `execute_into` already executes into caller-owned output. G2 conflates mapping validity with content validity, which EXO-220 already distinguishes. G3 is the native WHEN/DO execution witness that #2332 retired and recorded as a research requirement, not a TFLite-specific gap. G4 and G5 are DT logical shape and registered behaviour configuration, not DR extensions. The reconciled table directly below supersedes the original gap rows, which are kept further down as history.

## Reconciled G1–G5 (2026-12-15; supersedes the gap rows further down)

**Read against:** lance-graph `04ab05c07`, #2160, #2332 and #2345, EXO-220/332/469/471/152/555/640 (descriptions only, not their comments), the five docs named by the operator, mask-risc `exec.rs` / `ir.rs`, `dt64/src/dr.rs` in full, and the retired `act.rs` at `719c575`. An Opus subagent did the read; the full report is in the session scratchpad. Rows marked VERIFIED were re-read at the source by the orchestrator.

**Invariants:**
- The #2160 register shape `identity[index].key : identity[index].value` holds.
- DR routes, DT interprets, Quack / mask-RISC / ndarray execute, the source owns values, IAM authorises.
- FACET STRIDE / native strided SIMD is the preferred realization; GEMM is an optional realization of an admitted contraction (DECISION, operator, 2026-12-15).

| gap | classification | evidence | owner |
|---|---|---|---|
| G1 "no writable destination" | **incorrect architectural premise** | DR holds no value by design and execution is Quack's (VERIFIED `dr.rs:4-8, 18-20`). Caller-owned output already exists on the execution side: mask-risc `execute_into` / `Out` / `Scratch::over`, which allocate nothing (`exec.rs:222-259, 1371`); dense per-row `BlendI32` (`ir.rs:336-339`); ndarray `vsadd` / `vsmul` / `vsdiv` / `sigmoid_f32` / `conv2d_f32` into an `ArrayViewMut`; and a `borrow_all` → strided AMX → `&mut [f32]` path with no copy of A (`shape.rs:296-322, 744-792`). `_assign` aliasing routes exist for mask words only | execution side, caller memory |
| G2 "a write kills every binding" | **incorrect premise for content writes** | Only an explicit `advance(&mut self, revisions)` moves a frame (VERIFIED `dr.rs:426-438`); nothing in `dr.rs` makes a content write advance. EXO-220: a pure address binding stays valid across a content change. The retired `act` changed data without moving its cycle, under one exclusive borrow (`act.rs@719c575:32-47`) | source owner pairs frame and bytes (`lane.rs:83-94`) |
| G2′ (residual) | **open candidate inconsistency, not a finding** | One `FrameRevisions` seals source, relation map and coordinates together, and `check` is all-or-nothing: it refuses `SourceChanged` (VERIFIED `dr.rs:467-484`). The replay key says data version, DR reference and BindStore version move independently, and a resolved key position depends only on the DR reference (VERIFIED `register-contract-reconciliation.md:118-139`). Falsifier: advance only `source`, then `borrow_all` → `SourceChanged`, where EXO-220 predicts that a pure address binding stays valid | DR / replay-key owner; operator decision |
| G3 "no f32 word executor" | **retired witness requiring native reconvergence** | #2332 removed `act` / `apply` / `cascade`, the only native WHEN/DO path, and records that as a research requirement. The F301 lens executes nothing (VERIFIED `tflite.rs:15-17`). mask-risc lane kinds are integer, mask and strided only (`ir.rs:16-41`); f32 lanes for the method ISA are open in EXO-471. Falsifier: nothing in the tree consumes a `(MethodRef, LaneBinding)` pair for an `F3__` word | native WHEN/DO reconvergence (EXO-471, EXO-152 D-NAM-4); not TFLite's to solve privately |
| G4 "256-field cap, no n-d extent" | **incorrect premise** | `MAX_FIELDS` caps basis positions, which are `u8`, not elements (VERIFIED `lib.rs:291-292`). Elements are rows, whose length the socket does not know (`lane.rs:148-151`). `VirtualObject` keeps M = fields and K = identities apart (`shape.rs:18-29`). Open: no production DT64 type declares a lane's n-d logical shape; whether a graph is one class is Q2 (`tflite.rs:29-30`) | DT (logical shape), ndarray (strides) |
| G5 "no slot for operator options" | **existing capability not composed** | `Arg::Const(i64)` exists (VERIFIED `lib.rs:176-177`). Arity is per-lens table content, and F301 already passes axes, perm, shape, begin / end / strides as inputs (`tflite.rs:78-89`). Fixed per-site configuration is not a runtime call parameter; where call parameters travel is open (`classid-on-do-call-shape.md:118-124`) | registered behaviour configuration (DT64 / lens) |

**The five meanings of "write":**
- **Writable numerical destination:** the execution side, in caller memory (`Out`, `Scratch`, `ArrayViewMut`, `&mut [f32]`).
- **Registered effect target:** `Effect.target: u8`, a field position, never memory.
- **Source-owner mutation authority:** the owner. Landing by address is open in the EXO-555 write-path entry (2026-12-08) §10.
- **DR addressing:** `FrameStore`, `MapTable`, `LaneAddr`.
- **Publication and landing:** downstream of the owner. IAM is separate.

**Operators by mathematical purpose** (22 operators in the three face models and Blendshape):
- **Element-wise:** Add, Mul, Div, Sqrt and Neg have ndarray `vml` primitives. Sub and SquaredDifference have no named primitive. Rsqrt is two operations.
- **Masked selection:** Relu and Prelu. Only Pm / i32 versions exist (`relu_pm`, `BlendI32`).
- **Neighbourhood fold:** Conv2d has `conv2d_f32`, but that is channel-first and TFLite is NHWC, so parity is open. DepthwiseConv2d has no primitive.
- **Dense contraction:** only 1×1 convolution (`PmMac::fold`, strided AMX). GEMM is optional.
- **Reductions:** Mean, Sum and MaxPool have i32 / Pm forms only.
- **Coordinate reinterpretation:** Reshape, Transpose, StridedSlice, Pad (a boundary test inside the fold) and Concatenation (writes into sub-ranges).
- **Law-derived:** Logistic (`sigmoid_f32` or an admitted LUT) and constant Dequantize (`cast_f16_to_f32` at prepare). `LawProgram` is integer-affine only (`lane_law.rs:17-27`).

**Under native strided folds:** G1, G4 and G5 are not DR gaps. G2 is not one for content writes; only the residual G2′ stays open. G3 narrows to registered-DO dispatch plus missing ndarray f32 primitives and parity work, which are ndarray gaps, not DR gaps. Strided versus GEMM is unmeasured on these models. The #2417 FaceMesh measurement (4,047 allocations, 116.5 MB) remains the falsifier.

**Intermediates (working model, not measured):**
- **Must exist:** the outputs of a fold or contraction that feeds another fold, reductions that are broadcast again later, and tensors consumed at a different geometry. Owner: execution-side caller scratch, sized once and reused ("ALU state, never a result", `exec.rs:1358-1360`).
- **Need not exist:** element-wise chains fused into their consumer, and every coordinate reinterpretation.
- **Constants and graph inputs:** source-owned and lent.
- **Graph outputs:** the caller's destination. Landing them as SoA lanes is the owner's open write path.

**#2345 applies as a read-shape witness:** one relation with views, no copied lanes, the oracle compared in place, decoding only at the edge, differences recorded. It does not witness owner convergence: the Cube still copies its intake.

**Open:**
- G2′.
- What executes registered DO for `F3__` words.
- Where a lane's n-d logical shape is declared.
- Whether a graph is one class or one method per site.
- The missing f32 primitives and NHWC parity.
- A measured strided-versus-GEMM comparison.

**Not read:** `dr/pair.rs`; `lane.rs` past line 480; the #2160 / #2345 changed source apart from `lane_law.rs`; the Linear comments.

## Ruling this answers (DECISION, operator, 2026-12-15)

DR `borrow_all` is the execution contract, not a memory optimisation. DT64 BindStore and F### registered behaviour are mandatory, and so are ndarray borrowed numerical operations where they apply. The required shape is **TFLite configuration → DT64/F### → DR `borrow_all` → ndarray**. The rejected shape is DR → TFLite interpreter → private tensor execution. The interpreter stays only as numerical oracle and differential witness. The earlier allocation-reduction authorisation is superseded. Its patch (broadcast index removal, bit-exact on 2,450 tensor fingerprints) is kept unmerged in a stash, not in the repository.

Also rejected: a new tensor arena, an interpreter-specific memory planner, a second binding authority, private storage recycling, face-specific DR extensions. A missing capability must be shown as a generic DR gap, with citations and a falsifier.

## Method

An Opus subagent read the DR/DT64 contract docs, `lance-graph-dt64` (`lane.rs`, `lib.rs`, `relation.rs`, `rubicon.rs` and `tflite.rs` in full; `dr.rs` in part), `lance-graph-r2il`, `foundry-parity-lab`, OGAR hotplug, the ndarray `vml` / casts primitives and the whole TFLite execution path. Claims marked VERIFIED were then re-read at the source by the orchestrator. The others carry the subagent's citation.

## The required path, step by step

| step | existing surface | generic gap | falsifier |
|---|---|---|---|
| 1. graph → registered class (tensors as fields, sites as an ordered `Effect` list) | `BindStore::register`; `Effect { target: u8, algebra, args }` (VERIFIED `dt64/src/lib.rs:161-185`); dataflow check over a topological op list; Rubicon as precedent | **G4:** a class basis is at most `MAX_FIELDS` positions (VERIFIED `BasisTooWide`, `lib.rs:1413-1417`; `Effect.target: u8`) and there is no n-d extent. **G5:** a word binds by operand count only, so operator options (stride, padding, activation, axis) have no slot | G4: register a class over more than 256 fields → `BasisTooWide`. G5: two CONV_2D effects differing only in stride get the same `binding_digest`; passing stride as `Arg::Const` → `ArityMismatch` (subagent: `lib.rs:456-514, 922-930`) |
| 2. operator site → F### word | `declare_tflite_f32`, `position_of_builtin` (`dt64/src/tflite.rs`) | none in DR. The F301 lens lacks DEPTHWISE_CONV_2D, PRELU, PAD, RELU and MAX_POOL_2D; that is lens table content | `admit_model` on the detector or FaceMesh → `Unregistered` |
| 3. resolve once, then `borrow_all` | `bind_lanes`; `borrow_all` checks once and allocates nothing (VERIFIED `dt64/src/lane.rs:661-687`); reuse across calls | none. A `LaneSource` over constants and inputs is simply unbuilt | — |
| 4. word → kernel | none for `F3__`: the TFLite lens "executes nothing" (VERIFIED `tflite.rs:15-17`); a model graph as a registered method is open (VERIFIED `tflite.rs:29-30`) | **G3:** the only word executor (R2IL over mask-risc) loads only U32 / I32 / U64 / mask lanes, keeps everything row-sized off its stack, and refuses lane-vs-lane arithmetic (VERIFIED `lance-graph-r2il/src/lib.rs:20-60, 229-232`) | an `IntAdd(Field, Field)` over two lanes → `LaneVersusLane`; an f32 lane has no load space |
| 5. write the effect's target | the target is named (VERIFIED `lib.rs:163`); nothing writes it | **G1:** no writable destination. `LaneSource::borrow(&self, …) -> Option<Lane<'_>>` (VERIFIED `lane.rs:81`) and `borrow_all(&self, …)` lend shared borrows only. **G2:** writing a source lane means advancing its `FrameStore`, which refuses every binding sealed before (subagent: `dr.rs:429, 467-484`; `lane.rs:461`) | G1: every lending method takes `&self` (closed search: `lane.rs`, `lib.rs`, `relation.rs`, `rubicon.rs`, `tflite.rs`). G2: bind lanes, advance the frame store once, then `borrow_all` → `Frame(…)`, even for lanes the write never touched |
| 6. ndarray numerics | `vml::vsadd` / `vsmul` / `vsdiv` / `vssqrt` / `vsneg` read `ArrayView` and write `ArrayViewMut` (VERIFIED `vsadd`/`vsmul`: one F32x16 add or multiply per element plus a scalar tail, bit-identical to the scalar kernel); `cast_f16_to_f32_batch` | the `ArrayViewMut` has no DR home (G1). Conv, depthwise, Prelu, Pad, Relu and max-pool have no parity-exact named primitive; that is an ndarray gap, not a DR gap | — |

**G1, G2 and G3 are generic:** they block any registered behaviour whose result is a dense lane, whether an SQL update, an ONNX graph or a TFLite graph. None of the falsifiers needs a model file. Only one end-to-end DT64 → DR → executor chain exists, the relational polyfill `0xFFFF::0xF000` (`r2il/src/polyfill.rs`, `binding_native.rs`; `foundry-parity-lab/src/method.rs` takes its lanes from `borrow_all`). It ends in folds that produce scalars and masks, never a dense output lane.

## Allocation classification (from the measurement)

- **1, already an existing DR binding:** the per-site `decoded` / `ins` / `out_t` vectors, the result container, input intake, and the static Transpose / Slice index vectors (positions resolved once, `borrow_all_at`). For constants and graph inputs this holds fully. For intermediates it is blocked by G1. Reshape is covered by the contract text but has no DT64 type (G4).
- **2, an ndarray borrowed operation:**
  - Add / Mul broadcast indices: `vsadd` / `vsmul` over a broadcast view, bit-identical.
  - Sub, Less, int8 binary and the Prelu α: generic `Zip`; no named primitive.
  - DEQUANTIZE's `Vec<F16>` copy is removable: `F16` is `repr(transparent)` over `u16`, and `cast_f16_to_f32_batch` takes `&[F16]`.
  - `add_mul_f32` is a single-rounded FMA, so it is not parity-exact.
- **3, oracle or diagnostic only:** the parity-lane DEQUANTIZE recompute (it exists because `registered.rs:240-245` refuses a preparation with skipped sites), `run`'s full tensor dump, Hook `observe`, the registered oracle.
- **4, generic DR gap:**
  - kernel output data (G1);
  - `vals` retention and output clones (G1, G2);
  - the per-`Value` shape vector (G4);
  - concatenation / gather outputs (G1);
  - runtime-index Gather (not admitted, ADMISSION B).

## Where the TFLite path bypasses DR

- No `LaneSource` and no `borrow_all*` call anywhere in `lance-graph-tflite`.
- Constants are copied into a private store, and inputs are moved in rather than borrowed.
- Operands are re-resolved per call although `op.inputs` is static.
- Dispatch is a `Builtin` match. The registered path re-admits the model and every site per run (`registered.rs:246, 273`) although the registration is immutable.
- No class or method is registered for a model graph.
- Outputs and intermediates are owned by the interpreter.
- `Hook::replace` is a second dispatch interface.
- `LaneHook` caches transposed weights keyed by buffer id, not by DR identity and version.
- `Resident9` is a private Codec9 format, not a `PresenceSource`.

## Open

- **G1:** whether DR should ever lend a writable destination, and who owns tensor storage when a graph is a registered method. This is the central decision; nothing is proposed.
- **G2:** whether a write can advance only the lanes it touches without invalidating unrelated bindings (`dr.rs` only partly read).
- **G3:** whether the word executor gains f32 / f16 lane kinds and lane-vs-lane arithmetic, or another existing executor takes the F3__ words.
- **G4 / G5:** an n-d extent and wider class bases; where operator options travel. The second ties to the two owner decisions pending in `classid-on-do-call-shape.md`: the duplicate `on` mask, and where call parameters travel.
- Whether parity-lane DEQUANTIZE may be executed once at preparation with its operator identity and certification evidence intact (the registered gate must not be weakened).
- Whether `ndarray::hpc::linalg::conv2d_f32` and `axpy_f32` are bit-identical to the reference accumulation (not read).
- FlatBuffer constant alignment, which decides whether f32 constants can be lent in place.
- CLAUDE.md still cites `lance-graph-mailbox-lanes/src/act.rs` for the BindStore → R2IL path, but that crate was retired in `fb2e1373c` (EXO-469); its successor was not located.
- `improved.rs` and `certify.rs` were not read.
