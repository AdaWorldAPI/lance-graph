# D-OCRL: OCR lanes as registered behaviour, voted and labelled by folds

**Status:** PROPOSED / DOCS ONLY. Nothing built or measured here.
**Follows:** D-TFLP-LAB-1 (#2299), D-TFLP-LAB-2 (#2301, #2305), the PaddleOCR
polyfill lane (#2296), D-NSL-W0W1.
**Reads:** `.claude/knowledge/classid-on-do-call-shape.md`,
`.claude/knowledge/dr-dt64-locality-execution-contract.md`,
`.claude/plans/d-dt64-6-routing-bindstore-behavior-v1.md`,
`.claude/plans/d-tflp-tflite-palette-polyfill-capstone-v2.md`.

## 0. Correction this plan starts from

The first proposal (this session, 2026-12-04) was to promote the two lab lanes
into a crate the paperless archive calls directly. The owner rejected it:

> I don't like that you want to handroll ocr instead of registering it via
> F### polyfill mask-risc DR DT64 and quack

So no consumer calls an OCR lane as a Rust function. A lane is registered
behaviour: ON × WHEN × DO in the `BindStore`, its operators polyfilled over
ndarray, its population lent by `borrow_all`, its folds run by mask-RISC /
Quack. The three synergies the owner asked for (#1 a second reading for
doubtful lines, #2 lane agreement as training labels, #3 the vote covering
EasyOCR's full stops) are all expressed in that shape.

## 1. What exists (read first-hand at `c55eb6967`)

| Piece | Where | Grade |
|---|---|---|
| ONNX op signatures as items of one lens, ON × WHEN × DO over `lance-graph-onnx` / ndarray | `crates/tract-harvest-probe/src/registry.rs` (`ONNX_LENS = 0x0F00`, a lab classid, not OGAR-minted) | VERIFIED-IN-CODE |
| PaddleOCR line recognizer through that registry, equal to ORT argmax on 98 inputs | `tract-harvest-probe/examples/paddle_recognize.rs` | MEASURED (#2301) |
| EasyOCR TFLite recognizer on native kernels, 38/38 sites certified as CE64 registers | `crates/lance-graph-tflite` (`kernels.rs`, `certify.rs`) | MEASURED (#2299) |
| `BindStore::register` / `register_derived`; `MethodBinding` carries `on`, `when`, `reads`, `effects` | `crates/lance-graph-dt64/src/lib.rs` (`pub struct MethodBinding`, `pub fn register`) | VERIFIED-IN-CODE |
| Behaviour lens = right half `0xF000..=0xFFFF` | `is_behaviour_lens`, `lance-graph-contract/src/class_view.rs:1053` | VERIFIED-IN-CODE |
| A registered method executed from its `MethodRef` over lent lanes, guard lowered once per binding | `crates/foundry-parity-lab/src/method.rs` | VERIFIED-IN-CODE (lab) |
| NSL neighbour selection over interned ids and one feature table | `crates/lance-graph-nsl` (25 tests pass, 2026-12-04) | TEST-PINNED |
| Keep / fix as thought-git lanes, decided by the resolver; branch overlay DTO | tesseract-rs `tesseract-paperless/src/consistency.rs` | VERIFIED-IN-CODE |

Gaps found while reading:

- **TFLite has no lens.** `lance-graph-tflite` runs its operators as
  hand-written kernels and certifies them; nothing registers an op signature.
  `d-tflp-tflite-palette-polyfill-capstone-v2.md` never mentions registration.
- **`ONNX_LENS` is not a behaviour lens.** `0x0F00` has a right half below
  `0xF000`. Under D-DT64-7 D11'' a global algebra primitive is
  `0xFFFF :: 0xF###`. `registry.rs` itself says a production lens is minted
  in OGAR and activated through `hotplug`.
- **Paddle needs Python to run.** `tools/paddle_lines.py` pins one model per
  input width with ONNX Runtime before the Rust polyfill can run it.
- **Tesseract-rs depends on none of these crates.** The dependency runs the
  other way (`lance-graph-tflite/tools/tess_runner.rs`).

## 2. The shape

Three layers, each registered, none called by hand.

1. **Operators (algebra, `0xFFFF :: 0xF###`).** Every ONNX and TFLite op
   signature the two recognizers use is an item of a behaviour lens. DO is the
   polyfill (`lance-graph-onnx`, ndarray fixed point), WHEN the typed guard
   over shapes, dtypes and constant operands. The certification registers stay
   what they are: evidence against the reference kernels, never the
   behaviour.
2. **Recognizers (models).** A recognizer is a registered composite over the
   op items. How the `BindStore` holds a graph is OPEN (Q2).
3. **Consumer (paperless, `<Domain::AppId> :: 0xF###`).** Paperless
   registers `second_reading[lane]` per recognizer. WHEN is a Kleene guard
   over the word-confidence lane (`conf < 95`; a missing confidence is UNKNOWN
   and does not run the method). Reads are the crop lanes by
   `WideFieldMask`. Execution follows `foundry-parity-lab::method`: admit the
   reference, bind exactly the reads, lower the guard once per binding, run
   the kept program over `borrow_all`.

The folds (synergies #2 and #3) run over results, not text:

- Each lane writes one `u32` result lane on the crop coordinates: the line's
  text interned into a codebook id at intake. All lanes share coordinates, so
  the vote is one aligned pass (the ruler against the stack).
- Lanes: A = Tesseract, B = PaddleOCR, C = EasyOCR.
- Agreement: `ab = eq(A,B)`, `ac = eq(A,C)`, `bc = eq(B,C)`. Vote mask
  `ab | ac | bc`; the picked lane per crop by mask select. Agreement count is
  a `Count` terminal.
- **No fallback in the fold.** A crop where no pair agrees stays open; it
  is not filled from one lane. The 70/70 and 28/28 exact figures in the
  three-lane entry include `score_lanes.py`'s PaddleOCR fallback; agreement
  alone is 67/70 lines and 27/28 cells. Whether a consumer resolves an open
  crop is D-OCRL-5's resolver decision, not the vote's.
- **#3 full stops:** EasyOCR's wrong full stops are crops where `ab` holds
  and `ac`, `bc` do not. The vote already replaces them; no special case.
- **#2 labels:** `(ab & !ac) | (ac & !ab) | (bc & !ab)` marks crops where two
  lanes agree and the third differs. That mask is Explore: it stays outside
  the `BindStore` (D-DT64-7 D2) until something is registered from it. NSL
  neighbour selection reads the interned ids and links one word across
  documents; nothing here trains.
- **#1 in the archive:** a voted reading enters `consistency.rs` as another
  offer beside keep and fix, decided by the same resolver.

## 3. Deliverables

Tests first in every row; each gate is a falsifier with a disable run.

| D-id | Deliverable | Gate |
|---|---|---|
| D-OCRL-0 | this plan, board rows | merged |
| D-OCRL-1 | TFLite op signatures as items of a behaviour lens (the `registry.rs` shape), EasyOCR resolving every node through it | 38/38 sites resolve; output equal to the certified run on all 9 strata; an unregistered signature refused by name |
| D-OCRL-2 | ONNX at `0xFFFE :: 0xF000`, TFLite at `0xFFFD :: 0xF000`, in the contract's public family ledger (Q1 decided) | `is_behaviour_lens` true; old lab classid refused; ONNX done in the family-ledger PR, TFLite with D-OCRL-1 |
| D-OCRL-3 | the vote and label folds as a mask-RISC program over three result lanes | on the 98 measured crops the agreement mask holds on exactly the crops `score_lanes.py` counts as agreeing (67/70 lines, 27/28 cells), each picked reading equals its agreeing pair, and the 4 crops with no agreeing pair stay open (no fallback lane inside the fold); disable: drop `ab` and the full-stop crops reappear |
| D-OCRL-4 | paperless `second_reading[lane]` registered and run over lent crop lanes | runs only on crops below the guard; UNKNOWN confidence never runs |
| D-OCRL-5 | voted reading as a resolver offer in `consistency.rs` | an agreeing pair outranks a lone low-confidence reading; a three-way split stays open |
| D-OCRL-6 | label mask to NSL neighbour selection | neighbours for a seed crop are crops of the same interned id |

Folds are reported in ns per crop, at most µs per batch.

## 4. Open decisions (owner)

- **Q1** ~~Which address do the operator lenses get?~~ DECIDED (owner,
  2026-12-05): the left half `0xF000..=0xFFFF` names a global polyfill
  family (`0xFFFF` core: mask-RISC, relalg; `0xF000..=0xFFFE` other global
  patterns such as ONNX, TensorFlow, work time, doc-ir, RBAC, tickets). A
  minted concept below `0xF000` is for one consumer only (zammad-rs,
  odoo-rs, the OCR recognizers on `0x08XX`), minted in OGAR and pulled
  through hotplug. Families used inside lance-graph are not minted in
  `ogar-vocab`; in return their behaviour is public, and access is decided
  by the calling consumer's RBAC. Ledger:
  `lance_graph_contract::polyfill_family` (`0xFFFF` core, `0xFFFE` ONNX,
  `0xFFFD` TFLite).
- **Q2** How a recognizer graph is a registered method. Read
  `d-dt64-5-native-method-onnx-timeseries-v1.md` before proposing anything.
- **Q3** Paddle's per-width pinning without Python: pin shapes in Rust at
  binding time (one binding per width), or admit a symbolic width.
- **Q4** A model forward is about 100 ms per line in tesseract-rs. The P0
  no-millisecond rule has no carve-out for it. A forward is not a fold, but
  the rule names no such distinction. A ruling is needed before any lane
  timing is reported here.
- **Q5** German: EasyOCR's charset has no ä ö ü ß, and paperless defaults to
  German. Whether the PP-OCRv5 latin dictionary covers them is not read yet.
- **Q6** Who owns the crop lanes and their frames: the archive's page raster
  as a `LaneSource`, with crop staging counted as boundary-4 copies.

Models are fetched at Docker build with sha256 pins and never committed
(owner, 2026-12-04). A missing model disables its lane with a startup log
line.
