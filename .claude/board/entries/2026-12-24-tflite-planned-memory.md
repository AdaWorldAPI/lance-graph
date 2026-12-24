# D-TFLP-MEM-1: inference in planned, reused memory

**Status:** MEASURED (EXO-631). Crate `lance-graph-tflite`, modules `plan`,
`program`. Models: MediaPipe face detector, face landmarks, blendshapes
(float16 exports) and the closed int8 blendshape export.

## What was there to reuse

| Need | Existing | Used |
|---|---|---|
| A prepared step list whose operands are slots, run in memory the caller owns, allocation at one place | `lance-graph-mask-risc`: `Program`, `Scratch::for_program`, L1 "execute never allocates" | The contract and the names. Not the type: its slots are one tile of `u64` mask words each and are never given to a second value. |
| Write target disjoint from what is read | mask-risc `Scratch::split` (`split_at_mut`) | `slice::get_disjoint_mut`, the same for up to six windows |
| Operator identity | `BindStore` + lens `0xFFFF::0xF301` (`registered.rs`) | Unchanged. `LaneBinding` lends a source's own lanes read-only at `u16` positions; an intermediate is written, has no owner outside the run and no row order, so it is not a lane. No class or lens is minted for a memory layout. |
| Presence beside value | Codec9 lanes (`resident.rs`), PRESENCE STRIDE | Two register files, `U8` magnitudes and `u64` planes; `Lanes` / `LanesMut` are views, `Resident9` delegates to them |
| Stale handle after a slot is reused | thought-git `SlotPool` generations | Not needed: outputs borrow the scratch, so a stale read does not compile |
| Framebuffer | ndarray `Renderer` (two fixed frames), `PyramidShader::tick` | Nothing to take: fixed sizes, and `tick` allocates |

First write, last read, lifetime intervals and address reuse were not found in
the files read (dt64, mask-risc, quack, thought-git, contract `register128` /
`lane_law`, planner `ir`, ndarray `simd_stride`, `codec8/9`, `framebuffer`,
`renderer`, `ctu`, `plane`, `arrow_bridge`). `plan.rs` adds only that, over
`(cells, first step, last step)`.

## Memory, in bytes

| Model | Interpreter, peak heap in one run | Live values, lower bound | Planned capacity | Holes | Taken with 64-byte start |
|---|---|---|---|---|---|
| Detector | 10,231,112 | 1,376,256 | 1,376,256 | 0 | 1,376,316 |
| Landmarks | 50,333,080 | 3,145,728 | 3,145,728 | 0 | 3,145,788 |
| Blendshapes | 4,289,492 | 174,080 | 197,632 | 23,552 (12 %) | 197,692 |
| Blendshapes int8, codes | 639,431 | 37,832 | 43,784 | 5,952 | 43,907 |
| Blendshapes int8, Codec9 | — | 60,433 | 60,465 | 0 | 60,707 |

- Alignment inside a file costs 0 for the float models and the int8 codes, 32
  bytes for the Codec9 lanes. Live values, alignment and holes add up to the
  capacity.
- The lower bound is lower than the first estimate for blendshapes (0.30 MB)
  because binary16 constants are no longer widened into activations' memory.
- One scratch for the three float models in turn: 3,145,728 bytes, against
  4,719,616 for three. It is the largest of them, file by file.
- Allocations in a run, the first included: 0 (before: 1,174 / 3,580 / 1,461 /
  1,194).
- Process, three float models in turn: highest resident 60,760 KB before,
  17,440 KB after. WASM linear memory for landmarks: 12.9 MB and constant,
  against 64 MB after interpreter runs.
- One untyped byte arena would need the same for the float models, 43,200 for
  int8 in either representation. Separate files cost Codec9 17 KB here and buy
  code without `unsafe` and a capacity that shows there is no f32 register.

## Same bits

Interpreter on `main`, interpreter after the refactoring and planned program
give the same bits on all four models and on graphs built in the tests (fan-out,
residuals, nested loops with swapped state, int8 as codes and as lanes, both
roundings). Also: several inputs through one scratch, every register overwritten
as soon as its last reader is done (three patterns), contexts in parallel, and in
Node and Chromium.

WASM against native, over 12 inputs: the detector and the int8 model are equal.
Landmarks differ in 1 of 17,232 values, blendshapes in 54 of 624, by at most 2
units in the last place, in the interpreter too. All are outputs of LOGISTIC,
whose float kernel calls the platform's `exp`; the int8 lane reads a 256-entry
table there.

## Rates (reported, not gates)

Native CPU, medians of five alternating rounds on a shared 4-core machine with
large spread, planned relative to the interpreter on `main`: detector 0.41,
landmarks 0.65, blendshapes 0.36, int8 as codes 0.80, int8 as Codec9 lanes 0.52.
Four contexts run 3.1 to 4.0 times as many inferences as one.

Two findings from getting there:

- Widening a PRELU's binary16 slopes per element made the planned landmark
  model slower than the interpreter. Slopes and biases are now widened once.
- All 69 PRELUs of the landmark model read a convolution or an addition nobody
  else reads, with one slope per channel. The producer applies the slope to its
  own `F32x16`; the step and its register are gone (222 steps to 153).
  A producer takes one slope; a second PRELU in a row stays a step.

Built without a CPU target, Codec9 lanes were twice as slow as codes; built for
the CPU they are the fastest int8 form. A timing without `target-cpu` grades the
wrong tier.

## Not done

- The int8 detector and landmark exports do not compile: no int8
  DEPTHWISE_CONV_2D, RELU or PAD kernel exists here, and PRELU runs in float
  islands. That is the Codec9 migration's work, not the planner's.
- LiteRT's int8 SUM and the QUANTIZE / DEQUANTIZE edges still compute in f32 on
  values that are not registers.
- A slice whose bounds are computed is refused. The EasyOCR model was not
  available, so its loop has only been covered by a graph of the same shape.
- No consumer uses it yet.
