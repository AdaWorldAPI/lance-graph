# 2026-12-04 — EasyOCR TFLite recognizer on native kernels, certified per operator as CE64 registers over W lanes

**Status:** MEASURED (lab). **Crate:** `crates/tflite-harvest-probe` (own workspace, excluded). **D-id:** D-TFLP-LAB-1. Specializes D-TFLP-5a/7 and D-NAM-2 in lab scope.

## What exists

- **Intake:** a zero-dependency, bounds-checked FlatBuffer reader (`fb.rs`) and a schema layer (`model.rs`). Slot numbers and defaults are pinned from the `schema_py_generated.py` that ships with `ai_edge_litert`. Unknown operators, custom operators, unsupported option values, sparsity, variable tensors and external buffers are typed refusals.
- **Kernels:** 22 builtin operators (`kernels.rs`). Every int8 requantization goes through `ndarray::simd` (`srdhm_i32`, `rounding_divide_by_pot_i32`, `multiply_by_quantized_multiplier{,_single_rounding}_i32`, `quantize_multiplier`). Float kernels keep the reference accumulation order.
- **Interpreter:** `exec.rs`, including WHILE, which runs cond and body subgraphs with an iteration bound. The plans listed control flow as refused for a first scope; this model's two BiLSTMs are four WHILE loops, so the probe runs them. The lab scope here is decided by the request, not by the plans.
- **Certification register** (`certify.rs`): one register per main-graph operator site, in the lance-context `Verdicts` shape. Lane `w` is a candidate realization, the word at `w` is one CausalEdge64, and a lane that does not apply is absent from the presence mask. Declared reading:
  - **Payload:** S = site, P = BuiltinOperator code, O = first output tensor index.
  - **Truth:** f = equal/compared cells; c = w/(w+1) over compared cells.
  - **Pooling:** strata are pooled by NARS revision over the exact cell counts (f = Σequal/Σcells, c = w/(w+1)), re-encoded once, and the mantissa is stamped Revision. Revising two already-encoded words with `CausalEdge64::revision` would lose the evidence (see Open).
  - **Topology2:** Direct for an operator run on the reference's own inputs; IndirectKnown for WHILE, whose body the reference does not expose.
  - **Certification3:** Supports = bit-identical in every stratum; Related = within one code / 1e-4; Associated = some cells equal; Causes = Supports, and a do() on the site (swapping in a lane that is not exact there) changes the end-to-end output.
- **Lanes** (`lanes.rs`):
  - **W1:** double rounding (TFLM default).
  - **W2:** `TFLITE_SINGLE_ROUNDING`.
  - **W3:** every unary int8 operator as a 256-entry table generated from W1 and applied with `ndarray::simd::lut_u8`.
  - **W4:** f32 FULLY_CONNECTED on `ndarray::simd::matmul_f32_batched`.
  - **W5:** odd int8 tables through `ndarray::simd::lut9` on the sign-magnitude form.
- **Plan:** per site, the lowest exact lane, selected with the ABI filter on the certification bits.

## Measured

Model: EasyOCR recognizer, Qualcomm AI Hub v0.68.0, w8a8, sha256 `a6439adb…53fb`. The oracle is LiteRT with `OpResolverType.BUILTIN_REF` (reference kernels). Nine strata: tesseract-rs `corpus/lines/img_{16,24,40,64,100}`, one page_01 line, and the first line of page_02..04.

| result | value |
|---|---|
| sites with an exact lane | 38 / 38 |
| plan vs reference, observable cells per stratum | 0 differing of 7,044,558, on all 9 strata |
| output codes `[1,199,97]` | 19,303 / 19,303 on all 9 strata |
| CONV_2D (7 sites) | W1 exact; W2 Related (within one code, e.g. 14,720,250 / 14,745,600 at site 3) |
| int8 FULLY_CONNECTED (3 sites) | W2 exact; W1 Related (e.g. 456,732 / 458,496 at site 26) |
| first-layer LSTM loops (sites 20, 22) | W1/W2 exact; W4 Related (127,943 / 458,496 bit-equal) |
| `Causes` (intervention changed the output) | sites 3, 5, 7, 8, 10, 11, 13 (conv), 26, 35, 36 (FC), 29, 31 (second-layer LSTM with W4) |
| interventions that did not reach the output | sites 20, 22: W4 inside the first LSTM layer is absorbed by the later int8 quantize |
| W3 LUT | exact everywhere it applies (QUANTIZE, SUB, MUL, DEQUANTIZE, and the DEQUANTIZE inside loop 22) |
| W5 `lut9` | applies only at site 2 (MUL by a constant, zero points 0, odd over all 127 code pairs and f(-128) <= 0); exact there; refused for every other table |

Findings:

- **The reference build mixes rounding modes.** Its CONV_2D path reproduces only under double rounding, and its FULLY_CONNECTED path only under single rounding. No single global setting is exact. A per-site choice certified on the register is.
- **"The TFLite output" depends on the kernel set.** LiteRT's default (optimized) kernels agree with its reference kernels on only 11,253 to 15,238 of 19,303 output codes per stratum, with a maximum difference of 2 to 8 codes. Decoded text agreed where checked. The parity target is named: `BUILTIN_REF`.
- **Float LSTM exactness.** Rust `f32::tanh` / `exp` and the sequential f32 FULLY_CONNECTED reproduce every bit inside the WHILE loops on this platform (glibc libm). The SIMD matmul does not (W4 Related).
- **Unobservable outputs.** Two WHILE outputs nothing consumes (t65, t84, pass-through loop variables) differ from the reference dump on nearly every cell (stratum line1: 14 and 478 of 50,944 equal). That holds even while every tensor they could have come from matches, so the interpreter appears to reuse their memory. They are excluded as unobservable and are never compared.

## Falsifiers

- Disable 1 (average-pool rounding changed to truncation): the gate test fails at "every site has an exact lane".
- Disable 2 (`lut9` sign flipped): the gate test fails at "site 2: lut9 exact".
- Both were restored byte for byte (`cmp`).
- Can-fire: 12 sites are promoted to Causes. Can-stay-silent: sites 20 and 22 have a non-exact alternative lane and are not promoted.

## Open

- The end-to-end test is `#[ignore]` and needs the fetched model plus oracle dumps (`tools/README.md`); CI does not run it.
- Topology for WHILE stays IndirectKnown: the reference exposes no tensors inside a loop body.
- The `lines/img_*` strata are glyph images, not text lines. Only four strata are real text lines.
- The register is a probe type. Whether a certification word enters a contract type, and who owns the reading declaration (`Epi5Declarations` needs a classid), is not decided.
- `CausalEdge64::revision` on two words whose confidence is encoded as 255 returns f = 0, c = 0: the evidence weight `c/(1−c)` is infinite and the result is NaN, which packs to 0. Found by review on #2299 and reproduced (two 1,000/1,000 strata). This probe now pools exact counts instead; the instruction in `causal-edge` is unchanged.
- I could not find a recorded "TFLite 512 reached 99%" measurement in lance-graph or ndarray.
