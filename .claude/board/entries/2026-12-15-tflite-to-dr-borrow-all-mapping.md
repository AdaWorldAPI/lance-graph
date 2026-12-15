# Finding: mapping `Prepared::infer` onto the DR `borrow_all` execution contract

**Date:** 2026-12-15 · **Status:** OPEN — mapping only; no implementation authorised · **Crates:** `lance-graph-tflite` (lab), `lance-graph-dt64`, `lance-graph-r2il`, `lance-graph-contract` · **Coordination:** Linear EXO-640, EXO-152 (D-NAM capstone, D-NAM-4). **Companion:** `2026-12-15-tflite-prepared-infer-allocation.md` (the allocation receipt; its measurements are the falsifier of convergence).

> ⊘ **Under reconciliation (operator, 2026-12-15).** The G1–G5 framing below starts from the wrong ownership premise. G1 is not authorised as "DR lends writable tensor destinations": DR routes, DT interprets, Quack / mask-RISC / ndarray execute, and the source owns values. mask-risc `execute_into` already executes into caller-owned output. G2 conflates mapping validity with content validity, which EXO-220 already distinguishes. G3 is the native WHEN/DO execution witness that #2332 retired and recorded as a research requirement, not a TFLite-specific gap. G4 and G5 are DT logical shape and registered behaviour configuration, not DR extensions. A revised table, reconciled against #2160, #2332, #2345 and EXO-220/332/469/471/152/555/640, will replace this section. Until then, read the gap rows below as unreconciled claims, not findings.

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

## Allocation classification (from the receipt)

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
