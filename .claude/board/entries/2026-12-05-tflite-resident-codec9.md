# 2026-12-05 — Resident Codec9 activations in the TFLite recognizer: same output, 3 representation transitions instead of 15

**Status:** MEASURED (lab). **Crate:** `crates/lance-graph-tflite`. **D-id:** D-TFLP-LAB-1 (follow-up to #2319).

## What changed

- **Reference path restored.** `kernels::conv2d_i8` / `fc_i8` are the scalar TFLite reference again; #2319 had replaced them. The Codec9 path moved into a lane of its own.
- **`resident::Resident9`** holds an int8 tensor as canonical DR512 lanes, `v = q − zp`, in the layout `Codec9Runtime::encode_touched_batch` writes: one magnitude byte plus one presence/polarity bit per lane.
  - Every write goes through `ndarray::hpc::codec9::EpiLane9`, so `+0` is `P=1, M=0` and the never-touched sentinel is never written into a computed tensor.
  - #2319's private encoder wrote `+0` as `P=0`, which is the sentinel. It was harmless for a dot product, wrong for pooling; it is gone.
- **Resident kernels** (`resident.rs`) keep the reference contract: scale, zero point, saturation and rounding.
  - **CONV_2D / FC:** the requantized code goes straight into a lane, `clamp(mbqm(acc) + zo) − zo`. The dot is the SM9 pair `dot4_u8_i8_add_masked` over 64-lane `abakus::pm::Pm` blocks.
  - **MAX_POOL:** folds `max_pm`. A padding tap is never touched and is ignored; `+0` competes as a value.
  - **AVERAGE_POOL:** sums lanes exactly, moves the sum to code space (`Σv + count·zp`) and rounds half away from zero there.
  - **QUANTIZE:** from f32 into lanes; out of lanes, the requantization reads `v` directly, which is exactly `q − zp_in`.
  - **DEQUANTIZE:** `Codec9Runtime::decode_batch`.
  - **TRANSPOSE / RESHAPE:** move lanes in place.
- **Lanes W6 (double rounding) and W7 (single rounding).** Conv sites are exact only under double, FC only under single, as before.
  - The executor hands a non-resident hook int8 codes, decoding (and counting) any resident input. WHILE decodes its loop state once at entry.
  - `certify::plan_resident` prefers an exact resident lane at each site.
  - Certification feeds a resident lane its reference inputs in resident form, the representation it receives in a resident chain. That encode is the harness's and is not counted.

## Measured

| gate | result |
|---|---|
| 38 sites × 9 strata (`tests/easyocr.rs`) | W6 exact at every conv, pool, data movement, QUANTIZE and DEQUANTIZE site; W7 at every FC |
| resident plan vs LiteRT `BUILTIN_REF` | every observable tensor equal on all 9 strata, output included |
| representation transitions per inference | **resident 1 encode + 2 decodes**. The per-operator plan, #2319's pattern, takes 7 + 8; #2319 itself did 10 encodes. The single encode is the first conv reading MUL's int8 output; the decodes are the two WHILE entries |
| residency can-fire | forcing W1 at one interior MaxPool costs exactly +1 encode and +1 decode, with output unchanged |
| AArch64 / NEON | under qemu: all 22 unit and operator falsifiers green; every plan's output equals the same-machine reference plan |

ns per output element, `line1`, best of 5. The resident column is the kernel on an already-resident input:

| site | AVX-512 scalar | AVX-512 resident | AVX2 scalar | AVX2 resident |
|---|---|---|---|---|
| conv 3 (1 input channel) | 50 | 81 | 46 | 91 |
| conv 5..13 | 244–473 | 83–175 | 264–564 | 91–380 |
| max pool | 5.6–13.3 | 2.9–7.5 | 6.5–14.4 | 3.6–5.8 |
| average pool | 6.9 | 6.4 | 8.2 | 6.6 |
| FC 26 / 35 / 36 | 87 / 90 / 52 | 51 / 51 / 24 | 98 / 99 / 60 | 109 / 109 / 50 |
| encode, per element | — | 0.1–15 | — | 0.1–15 |

- **Memory:** a resident tensor is 1.125× its int8 size (+1 bit per lane). Measured on every site, e.g. 1 638 400 → 1 843 200 bytes.
- **Not committed here:** end-to-end latency, reported to the operator instead. It is out-of-fold and seconds-scale, and the f32 BiLSTM WHILE loops dominate it.

Falsifiers (`tests/resident.rs`, `resident::tests`), each with its disable run red:

| falsifier | disable | result |
|---|---|---|
| polarity: every (code, zp) against the canonical encoder | `+0` written as never touched (R1) | red, and also red on the pool test |
| padding: SAME pools on all-negative windows with one `+0` | padding taps compete as `+0` (R2) | red |
| rounding: zp 1, codes [0, 1] average to 1 | centred rounding (R3) | red |
| requantization: conv/FC with saturation, ReLU and both roundings | output zero point dropped (R4) | red |
| residency, operator level | a resident input re-encoded (R5) | red |
| residency, end to end | no resident TRANSPOSE (R6) | red |

## Retrieval (read-only consumer, `examples/retrieve_resident.rs`)

- **Keys:** the resident feature tensor feeding the BiLSTMs (199 columns × 256 lanes), read in place as `Pm` blocks and scored with `abakus::pm::PmMac`, exact.
- **Not used:** TurboVec9 centroid IDs, centring. The lanes are zero-point-relative only, as the quantization contract defines.
- **Leave-one-line-out nearest column, compared with the recognizer's own argmax class:**
  - all columns: 96.1 % (chance 82.9 %); 91.1 % of columns are class 0;
  - the 160 other columns: 71.2 % (chance 0.7 %).
- **Speed:** 78–96 ns per 256-lane dot including the cosine.
- **Caveat:** five of the nine lines are tesseract-rs synthetic ramp fixtures at different widths, not text, so some matches between them are easy.

## Open

- **Conv 3 is slower resident.** With 1 input channel, each filter row is a 3-byte run inside a 64-lane load. Mixing W1 there would cost one more encode.
- **AVX2:** FC 26/35 are about 10 % slower resident than scalar; run-to-run spread is ±15 %, so the end-to-end order of the per-operator and resident plans is not settled.
- **No Raspberry Pi or other ARM machine was reachable** (no computer attached). NEON was checked for correctness under qemu only; no ARM timing exists.
- **The x86 oracle does not hold on AArch64.** The reference plan differs from it in 14 of 19 303 output cells, in the f32 BiLSTM (platform `expf`/`tanhf`). Pre-existing, not Codec9. The certification gate is x86-only until it gets an AArch64 oracle.
- **Pre-existing build fix:** W4 (`matmul_f32_batched`) is now x86_64-only, because ndarray exports it only there. Before this, the crate did not compile on AArch64.
- **The MUL at site 2 still emits int8** (W1/W5). Emitting lanes from `lut9` there would remove the last encode.
- **Retrieval needs real text lines with labels;** the relation to TurboVec9 stored-SM9 recall is untested.
