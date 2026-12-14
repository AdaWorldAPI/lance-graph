# D-NAM-SHARED-1: one native float kernel set under lance-graph-onnx for ONNX and TFLite (EXO-628, PR F)

**Date** 2026-12-14 · **Status** PARTIAL, STOPPED BY OPERATOR (local commit, not pushed) · **Crates** `lance-graph-onnx`, `lance-graph-tflite` (lab), `tract-harvest-probe` (lab) · **Base** PR E (`claude/tflite-face-models`)

## Decision and stop

The float kernels of the TFLite improved lane moved into `lance-graph-onnx::nn` so
ONNX and TFLite are two frontends over one method set. The operator then clarified the
purpose of the TFLite path: storage and compute stay in u8 in the tanh-normalized
substrate (Codec9 / LUT9 / abakus pm), not float. This entry records what was moved and
what is half-done; it is not a direction for further float work.

## Moved (`crates/lance-graph-onnx`: `nn`, `nn_bounded`, `compare`)

- `nn::conv2d`: NCHW/OIHW and NHWC/OHWI/`Hwo` (TFLite depthwise, depth multiplier), `group`,
  stride, dilation, explicit pads, bias, fused ReLU; f32 or binary16 weights read in place;
  exact f64 products, `add_mul_f64` accumulation in a fixed tap order, one narrowing.
- `nn::{reduce_sum_f32, reduce_mean_f32}` (f64 accumulator, one narrowing; differs from
  ndarray `mean_axis` and from the LiteRT reference order), `nn::relu` (`NanPolicy::{Keep,
  ToZero}`), `nn::prelu`, `nn::pad` (generic over f32 / binary16 bits), `nn::max_pool2d`
  (`PoolNan`).
- `bounded::{rsqrt_f32, logistic_f32, squared_difference_f32}`: f64 evaluation, one narrowing,
  at most 1 ULP from the correctly rounded result (analytic bound, swept in tests).
- `compare`: comparison lane in Codec9 sign-magnitude code space through `ndarray::simd::lut9`
  (identity and sqrt-compander odd tables), plus exact-match rates of `lut9` against `lut_u8`.
- `Refusal` gained typed variants (Rank, Length, Group, ZeroParameter, Window,
  AxisOutOfRange, EmptyReduction).

## Frontends

- `lance-graph-tflite::improved` is now adapters over `nn` (NHWC/OHWI, SAME/VALID to explicit
  pads, TFLite NaN policy, FP16 constants as bits). The LiteRT-parity kernels in `kernels.rs`
  are unchanged. `F32Src` is an alias of `nn::Floats`.
- `tract-harvest-probe` Conv (NCHW/OIHW, group, dilation), Relu (`NanPolicy::Keep`) and
  ReduceMean (both forms) call `nn`. No f32 ReduceSum is registered, so none was changed.

## Measured

- Improved, parity and sequential-sum output digests on blendshape V2 (67 rows), face
  detector and landmarks (12 rows each) are identical between PR E and PR F.
- Accuracy gate vs float64 passes on all six outputs; parity lane bit-exact vs LiteRT.
- `lut9` reproduces the generator on 100% of the truth codes; `lut_u8` (8-bit index and
  output) on 17-62% (identity table 42-62%, sqrt table 17-46%).

## Half-done / not done

- tract-harvest-probe ORT-comparison suites (`tests/paddle_rec.rs`) were not run on the new
  Conv path (fixture fetched, run stopped); no clippy run for that crate.
- Deviations: MAX_POOL starts at `-inf` instead of `f32::MIN` in the improved lane (an
  all-NaN window gives `-inf`); CONV_2D accepts `group = c / filter_c`; depthwise accepts a
  depth multiplier from the filter shape.
- ndarray #453: `lut9`/`lut_u8` are 2.1-2.5x slower (outlined `[u8; 16]` map); not worked around.

## Landing on main (2026-12-14)

#2383 merged into `claude/tflite-face-models` after that branch's own PR (#2382) had merged, so
this work was not on `main`; it lands through `claude/onnx-shared-kernels-main`, with the two
Codex P2 findings on #2383 fixed (each regression test is red with its fix disabled):

- `compare9`: the scale is taken over finite reference values only, and an infinity agrees only
  with the same infinity (before, `[1, 2]` against `[inf, 2]` read as 2/2 equal).
- `nn::broadcast_pair`: the broadcast extent is the one that is not 1 (before, `[0]` against `[1]`
  became `[1]` and was refused).

Status of the direction is unchanged: oracle/evidence lane only (EXO-630).
