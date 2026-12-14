# D-TFLP-IMPROVED-1: improved IEEE float execution in lance-graph-tflite; face detector and FaceMesh V2 (EXO-628, PR E)

**Date** 2026-12-14 · **Status** SHIPPED-IN-PR (draft, local commit) · **Crate** `crates/lance-graph-tflite` (lab) · **Base** PR C (`e9f4cca`); PR D (dt64 lens gate) is not touched · **Consumer** EXO-628

## Decision

LiteRT `BUILTIN_REF` float math is not the target; ours has to improve on it. The
bit-exact kernels stay as `Math::LiteRtParity`, the evidence lane (certification
against LiteRT is only meaningful there, and every existing exactness test runs on
it unchanged). `Math::Improved` is the float lane for f32 graphs; acceptance is the
accuracy gate against a float64 evaluation of the same graph, not bit-equality.
`Math::ImprovedSequentialSum` is the diagnostic lane that isolates the wide MEAN/SUM.

**Pending operator decision:** later direction asked for a PmMac/Codec9-resident
default. It was measured, not built (see "Not done"): it cannot pass the gate.
`Config` has no default; every call site names its `Math`.

## What

New builtins (options typed, unsupported values refused): DEPTHWISE_CONV_2D 4
(depth multiplier 1, dilation 1), RELU 19, PAD 34 (`PadOptions` or none), PRELU 54,
and MAX_POOL_2D on f32. Builtin types 29 -> 33.

## Improved lane, per kernel (`src/improved.rs`)

| Op | Operands | Where it widens, and why | Roundings on the value path |
|---|---|---|---|
| FP16 constants (DEQUANTIZE) | binary16 | not run: `Prepared::new` forwards the FP16 constant as the DEQUANTIZE output once (49 / 74 / 251 ops); consumers widen in place | 0 (no copy of f32 weights, no per-inference op) |
| CONV_2D, DEPTHWISE_CONV_2D | f32 act x binary16/f32 w, f32 bias | to f64 for the product and sum: 11x24 = 35 and 24x24 = 48 significand bits, so every product is exact in f64 | products 0; sum: f64 `ndarray::simd::add_mul_f64`, ~k*2^-53 (not integer-exact, see Not done); 1 narrowing to f32 (RNE) after the f64 bias add |
| MEAN, SUM | f32 | f64 accumulator, input order; MEAN divides in f64 | sub-f32 f64 adds; MEAN 1 f64 divide; 1 narrowing |
| RSQRT, SQUARED_DIFFERENCE, LOGISTIC | f32 | evaluated in f64 (LOGISTIC on `vml::vdexp`) | 1 narrowing (LiteRT: 2, 2, 3 f32 roundings) |
| ADD, SUB, MUL, DIV, SQRT, NEG | f32 / binary16 const | binary16 widens exactly at use | 1 (single IEEE op) / 0 for NEG |
| RELU, PRELU(x>=0), PAD, MAX_POOL | f32 | none | 0 (selection); PRELU negative branch 1 |

Edge cases follow upstream: RELU is `std::max(0, x)` (-0.0 and NaN give +0.0); PRELU
is `x >= 0 ? x : x*alpha` (-0.0 stays, NaN stays NaN); MAX_POOL ignores NaN taps
(all-NaN window gives `f32::MIN`) and the first of -0.0/+0.0 wins; PAD copies bits,
negative paddings are refused. Layout: conv accumulates output-channel vectors,
`acc[pixel][oc..] += x * w_row[oc..]`, one widened weight row shared by a block of 16
pixels; depthwise accumulates channel vectors lane-wise.

## Accuracy gate (vs float64 truth, abs error, max / mean)

Truth: independent numpy float64 interpreter from exactly widened FP16 weights
(`tools/face_models_oracle.py`); LiteRT is only the comparison. 67 corpus rows
(blendshape), 12 seeded inputs per face model (3 strata x 4).

| model / output | LiteRT | parity lane | improved |
|---|---|---|---|
| blendshape V2 o0 [52] | 1.41e-5 / 4.99e-7 | identical (3484/3484 bit-exact) | 1.02e-6 / 6.80e-8 |
| face_detector o0 regressors | 4.69e-5 / 3.11e-6 | identical (172032/172032) | 1.18e-5 / 9.85e-7 |
| face_detector o1 classificators | 4.33e-5 / 9.76e-7 | identical (10752/10752) | 8.64e-6 / 2.68e-7 |
| landmarks o0 [1434] | 5.19e-4 / 6.86e-5 | identical (17208/17208) | 9.47e-5 / 1.60e-5 |
| landmarks o1 | 6.68e-5 / 2.89e-5 | identical (12/12) | 1.46e-5 / 5.16e-6 |
| landmarks o2 | 3.74e-5 / 5.15e-6 | identical (12/12) | 3.45e-6 / 7.97e-7 |

Gate (improved max <= LiteRT max and mean < LiteRT mean, per output): PASS on all six.
Wide sum measured: blendshape with sequential MEAN/SUM (`ImprovedSequentialSum`) is
1.40e-5 / 4.77e-7 against 1.02e-6 / 6.80e-8 with the f64 accumulator, so the wide
reduction is what moves the blendshape error; the face models have no MEAN/SUM.
Parity lane: blendshape 182/182 sites and 3484/3484 outputs exact; detector (164
ops) and landmarks (471 ops) bit-exact against `BUILTIN_REF` on every output.

## No-roundtrip changes

No per-inference DEQUANTIZE of constants and no f32 copy of FP16 weights; a run no
longer clones the constant table (`Prepared::infer`; `run` fills constants only for
inspection). No value is narrowed and widened again; no Codec9 encode/decode.

## Reuse (harvest)

Called: `ndarray::simd::add_mul_f64`, `hpc::vml::{vdexp}`, `hpc::quantized::F16::to_f32`,
`simd::cast_f16_to_f32_batch`. Mirrored: none. None found for NHWC/OHWI f32 conv
(`hpc::linalg::conv::conv2d_f32` is CHW, no bias, no SAME asymmetric padding, scalar),
RELU/PRELU/PAD/MAX_POOL f32 (only `abakus::relu_pm`), a public compensated sum
(`linalg::loss::kahan_sum` is private f32; `reductions::sum_f32` is not compensated).
`PowerSums`/`widen_bounded_*` and `jc::stats::anova_*` take integer codes or f64
groups; no float operand of these graphs is resident in Pm, so they were not applied
to the float reductions. Pillars and the onnx facade (`sqrt_f32`, `bounded`) held no
conv/reduction law. No cosine or Fisher-z occurs on any path of these graphs; LOGISTIC
is `1/(1+exp(-x))` in f64 on `vdexp`, no atanh/z detour.

## Not done

- **PmMac / Codec9-resident execution, and a lossless exact accumulator.** Measured
  instead. A Codec9 lane is 8 magnitude bits + sign; FP16 weights carry 11 significand
  bits. `face_models_oracle.py quant`: exactly representable as `code*scale` (per-channel
  max|w|/255): blendshape 0.9% (3964/446592), detector 1.3%, landmarks 0.6%; half the
  weights need all 11 bits, 87% need >= 9. Encoding them loses mantissa bits, so it was not
  shipped. An idealised lower bound (`... sim`: 255-level per-channel weights, calibrated
  255-level conv inputs, exact products and sums, no other error) gives max/mean abs error
  vs float64 truth of 17.2 / 1.13 (detector o0), 11.3 / 0.30 (o1), 49.2 / 9.64 (landmarks o0),
  against LiteRT 4.7e-5 / 5.2e-4: orders of magnitude over the gate, so the resident
  default stops here for a decision. Per-layer ANOVA over conv layers (eta^2 of per-layer
  error samples): detector 0.218 (layer op 143 worst, 15.9), landmarks 0.440 (op 21, 31.9).
  A lossless alternative needs an exact integer significand x 2^e accumulator (11x24 -> 35-bit
  products, exponent alignment, widen-on-range-growth); ndarray has `PmMacWide` and
  `widen_bounded_power_sums` for u8/i32 codes only, nothing for float significands.
- The f64 sum is ~k*2^-53 per step, not integer-exact (strict exactness is the item above).
- DEQUANTIZE of a non-constant FP16 tensor and a binary16 activation are widened by
  fallback, not consumed in place (no site in these models).
- TANH/LOGISTIC in code space (LUT8/LUT9, z-uniform): these graphs' LOGISTIC input is an
  f32 tensor, not resident codes; a code-space table would need an 8-bit mapping of the
  input (lossy). Left in f64 evaluation, one narrowing.
- Typed-refusal unit tests for the new options (needs a FlatBuffer builder).
- Millisecond timings are not reported (P0).
