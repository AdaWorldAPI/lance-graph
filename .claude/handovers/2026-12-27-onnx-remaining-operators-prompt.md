# Prompt: finish the ONNX operators we take from Tract

You take over the remaining ONNX operators in `lance-graph`. Work alone on this, report on Linear (EXO-655, card
EXO-663), and do not relay through Jan. This page is complete: read it once, then the files it names.

## 0. The count

| | |
|---|---|
| operators Tract registers in the standard ONNX domain (our pin `7de3660b`) | 163 |
| registered in our probe | **125** |
| **missing: your task** | **38** (section 4) |
| Tract also registers from other domains (`com.microsoft`, `ai.onnx.ml`, own names) | 20, only after Jan asks |

An older count of about 119 open operators is out of date: PR #2519 added 79 in one step.
"Registered" does not mean every type: the probe holds `float`, `int32`, `int64` and `bool` only.

## 1. Where things live

Rule: **the algebra goes to ndarray, `lance-graph-onnx` gives it the ONNX name, the probe checks the node and calls that name.**

| Layer | Place | Holds | Never holds |
|---|---|---|---|
| registers | ndarray `src/simd_avx512.rs`, `simd_avx2.rs`, `simd_avx.rs`, `simd_neon.rs`, `simd_wasm.rs`, `simd_scalar.rs`, `simd_nightly/` | one realization of each lane type (`F32x16`, `F64x8`, `I32x16`, `U8x64`, `I8x64`, `BF16x16`, ...) | ONNX names |
| facade | ndarray `src/simd.rs` | picks ONE file above **at compile time** by `target_feature`, and re-exports the kernels | intrinsics, scalar fallbacks |
| kernels over the lane types | ndarray `src/hpc/` (`unary.rs`, `reduce.rs`, `tensor_ops.rs`, `einsum_f32.rs`, `gemm_f32_wide.rs`, `gather.rs`, `checked_i64.rs`, `quantized.rs`, `codec8.rs`, `codec9.rs`) | one generic body for all processors | `#[cfg(target_arch)]` arithmetic |
| AMX | ndarray `src/simd_amx.rs`, `src/hpc/{amx_matmul,int8_tile_gemm,bf16_tile_gemm}.rs` | tiles; asked for **at run time** by `amx_available()` | a public promise: always reach it through a dispatcher |
| ONNX names | `crates/lance-graph-onnx/src/` | re-exports, attribute defaults, shape rules, typed refusals. `lib.rs` exact, `bounded` with a stated limit, `elementwise.rs`, `nn.rs` for layers | a second copy of a kernel, a graph, a dispatcher |
| fields | `crates/tract-harvest-probe/src/cheap_ops.rs` (newest), `registry.rs`, `generated.rs` (made by `examples/registry_codegen.rs`, never edited) | guard, attributes, opsets, a `do_*` function | a direct `ndarray::simd` or `ndarray::hpc` call: `tests/facade.rs` fails on it |
| Tract | git dependency, cold | types the graph; tells you which attributes exist | execution. We take the operator list and the rules, never its kernels |

Order of a change: ndarray PR first (its `master` must have the function), then the lance-graph PR.

## 2. What to reuse

Look here before writing a kernel. Paths are `ndarray::simd::` unless noted.

| Need | Use | Limits |
|---|---|---|
| element-wise float | `UnaryFn` (27 functions: Acos ... ThresholdedRelu, Gelu, GeluTanh, Swish, Clip) | f32, BF16, F16; 16-bit types correctly rounded, f32 at most 6 ULP |
| exp, tanh, sin, cos, erf, sigmoid, softmax | `lance_graph_onnx::bounded::*` | limits are in the docs there |
| reductions, any axes, with a map in the same pass | `ReduceFn` (Sum, Mean, SumSquare, L1, L2, LogSum, LogSumExp, Prod, Max, Min); `apply`, `across` | f64 sums, one narrowing |
| matrix product, exact products | `nn::matmul_f32`, `nn::Gemm`, `nn::Einsum` | f64 accumulation; Einsum takes f32 |
| convolution, padding, max pool | `nn::conv2d`, `nn::pad`, `nn::max_pool2d` | 2-D, NCHW or NHWC, groups |
| shapes and indices | `tile`, `triangle`, `gather_nd`, `scatter_elements`, `scatter_nd`, `one_hot`, `nonzero`, `compress`, `arg_extreme`, `running_sum`, `zip_broadcast`, `depth_to_space`, `space_to_depth` | re-exported in `elementwise.rs` |
| int64 arithmetic | `checked_binary_i64`, `range_i64` | overflow is an error |
| `u8 x i8 -> i32` product | `ndarray::backend::gemm_i8(a, b, c, m, n, k)` | the dispatcher: AMX, then VNNI, then scalar, same integers. `c` is overwritten |
| `i8 x i8 -> i32` | `matmul_i8_to_i32` | std + x86-64 only, or the `runtime-dispatch` feature. Do NOT feed it `u8` bytes: values from 128 turn negative |
| one dot product step | `I32x16::dot4_u8_i8_add`, `dot4_u8_i8_add_masked` | on every processor; raw 32-bit sums, no saturation |
| FFT | `ndarray::hpc::fft::{fft_f32, ifft_f32, fft_f64, rfft_f32}` | **length must be a power of two**, interleaved complex |
| casts to and from BF16/F16 | `lance_graph_onnx::cast_*` | to nearest, ties to even |

## 3. 8-bit, 9-bit and what ONNX means

Three different things. Mixing them gives plausible wrong numbers.

| | Code | Decode | Use here |
|---|---|---|---|
| **ONNX quantized** | `u8` or `i8` with `scale` and `zero_point` **given by the node** | `(q - zp) * scale` | all quantized operators in section 4 |
| **Codec8** (`ndarray::hpc::codec8`) | 8 bits; code space `Asym`/`Sym`/`UnitFull`, rounding `TiesAway`/`TiesEven`/`Floor`, scale fixed **at compile time** | by its type | not for a scale read from a node. `TiesEven` is the rounding ONNX wants; reuse the idea, not the type |
| **Codec9** (`ndarray::hpc::codec9`, tables with `lut9`) | one `u8` magnitude plus one plane bit `P`: -255..=255, zero point 0 | sign and magnitude times scale | our own evaluation lane, **never an ONNX result** |

Codec9 details that are easy to break:
* `P` is presence AND polarity. `P=1,M=0` is a real `+0`; `P=1,M>0` positive; `P=0,M>0` negative; **`P=0,M=0` means never touched**, so a value that rounds to zero must be stored as `+0`.
* `lut9` takes odd functions only and needs `table[0] == 0`. Use `lut_u8` for others.
* Signed product with 8-bit weights: two accumulators over the same magnitudes, `dot4_u8_i8_add_masked(m, plane, w)` minus `dot4_u8_i8_add_masked(m, !plane, w)`. Exact for all 512 codewords (test `sm9_pos_minus_neg_is_exact_for_every_codeword`). There is no 9-bit tile instruction.
* Measured on three face models, coded end to end: 9 bits beat 8 bits on every model, and **both missed every accuracy gate** (`.claude/board/entries/2026-12-15-face-models-coded-substrate-census.md`). Do not offer either as a drop-in for float.

ndarray's `quantize_f32_to_u8`, `_i8`, `_i4`, `_i2` **choose their own scale**. ONNX passes it in. Never give them an ONNX name.

`crates/lance-graph-tflite` has int8 kernels, and they follow TFLite: fixed-point multiplier and shift
(`quantize_multiplier`, `requantize_i32_to_i8`). ONNX states a real multiplier and rounds half to even. **Do not reuse the
requantization**, only ideas for the integer part.

Zero points with the `u8 x i8` instruction: compute `sum(a*b)`, then subtract `zp_b * sum(a)` and `zp_a * sum(b)` and add
`k * zp_a * zp_b`, all in `i32` with wrapping arithmetic. If `b` is `u8`, use `b' = b - 128` and `zp_b - 128`; if `a` is
`i8`, use `a' = a + 128` and `zp_a + 128`.

## 4. The 38 operators, in this order

One PR per step. Each step is useful alone. "New" means: no kernel exists yet.

**Step 0: carriers.** `src/value.rs` has `F32, I32, I64, Bool`. Add `U8` and `I8` (then `U32`, `U64` for BitShift). Touches `Value`, `DType::from_onnx`, `any_type!`, `any_pair!`, `Cast`, the shape operators, and `enc()` in `tools/gen_single_ops.py`. Nothing quantized works before this.

**Step 1: normalizations.** Composable from what exists: `ReduceFn`, f64 sums, element-wise.

| Operator | Build from | Watch out |
|---|---|---|
| LayerNormalization | mean and variance in one f64 pass per row | epsilon **inside** the root, default 1e-5; `axis` default -1 and normalizes all axes from there on; optional outputs Mean and InvStdDev; bias optional. `src/row_fold.rs` already fuses the spelled-out form: keep both equal |
| RMSNormalization | the same without the mean | opset 23 |
| InstanceNormalization | per channel over the spatial axes | scale and bias have shape `[C]` |
| GroupNormalization | reshape, then as above | opset 18 has scale and bias per **group**, opset 21 per **channel** |
| MeanVarianceNormalization | `ReduceFn` | `axes` default `[0, 2, 3]`; check the epsilon against the oracle |
| LRN | sum of squares over channels | the window is `floor((size-1)/2)` before and `ceil((size-1)/2)` after; `alpha` is divided by `size` |

**Step 2: quantized.** After step 0.

| Operator | Build from | Watch out |
|---|---|---|
| QuantizeLinear | f32 division, round half to even, add zp, saturate | per-axis (`axis` default 1), `block_size` from opset 21; refuse 4-bit, float8 and 16-bit types until carriers exist |
| DequantizeLinear | `(x - zp) * scale` in i32, then f32 | `int32` input has zero point 0 |
| DynamicQuantizeLinear | min and max | the range must contain 0; `scale = (max-min)/255`; the zero point is rounded and saturated. All zeros gives scale 0: check the oracle |
| MatMulInteger, ConvInteger | `gemm_i8` and the zero-point formula above | output `i32`, wraps; zero points may be per row or per column |
| QLinearMatMul, QLinearConv | the integer product, then one real multiplier `s_a*s_b/s_y`, half to even | bias of QLinearConv is `i32` at scale `s_a*s_b`. ONNX Runtime multiplies in f32: compare for equal codes and report every code that differs by one, do not hide it with a tolerance |

**Step 3: shapes and search.**

| Operator | Build from | Watch out |
|---|---|---|
| TopK | new, on `arg_extreme`'s traversal | equal values: lower index first; `sorted=0` leaves the order open; `k` is an input since opset 10 |
| Scatter | `scatter_elements` | deprecated name, opsets 9 and 10 only |
| BitShift | new | unsigned types only; a shift of the full width or more: check the oracle |
| NonMaxSuppression | new | strict `>` for both thresholds; `max_output_boxes_per_class` default 0 returns nothing; corners may come in either order; output `[n, 3]` int64 |
| ConvTranspose | adjoint of `nn::conv2d` | `output_shape` overrides `pads`; `output_padding`; the group layout of the weights is `[C, M/group, ...]` |
| Resize | new: one weight table per axis, applied axis by axis | the largest one. Start with `nearest` and `linear` for `asymmetric`, `half_pixel`, `align_corners`, `pytorch_half_pixel`; refuse the rest. `nearest_mode` default is `round_prefer_floor`; the scale is the given one, not output/input |
| GridSample | new | mode names changed at opset 20 (`bilinear` to `linear`, `bicubic` to `cubic`); cubic `a = -0.75` |

**Step 4: signal.** `HannWindow`, `HammingWindow`, `BlackmanWindow` (`periodic` default 1), `MelWeightMatrix`, `DFT`, `STFT`. Our FFT takes powers of two only: any other length needs a direct sum in f64 first, a faster method later. `DFT` has `axis` as an attribute at opset 17 and as an input from 20; the inverse divides by the length; the last dimension is 1 (real) or 2 (complex).

**Step 5: attention.** `RotaryEmbedding`, `Attention` (opset 23 and later). Compose `nn::matmul_f32`, `softmax_axis_f32` and masks. Many optional inputs and outputs: accept a narrow set, refuse the rest.

**Step 6: recurrent.** `RNN`, `GRU`, `LSTM`. Compose `gemm_f32_wide` with `UnaryFn`. Gate order in the weights is `i o f c` for LSTM and `z r h` for GRU; `linear_before_reset` changes GRU; `sequence_lens`, `direction`, `clip`, peepholes and `layout` each need a case or a refusal.

**Step 7: ask Jan first.**
* `If`, `Scan`: they hold subgraphs. The registry maps one node to one function and has no interpreter by design. Write a one-page proposal, no code.
* `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike`, `Multinomial`: ONNX fixes no generator, so no oracle can agree bit for bit. Proposal: refuse without a seed; with a seed use a documented generator and test the distribution.

**Not now** (other domains): ArrayFeatureExtractor, Attention variants (`GroupQueryAttention`, `MultiHeadAttention`), BiasGelu, CategoryMapper, ConstantLike, FastGelu, GatherBlockQuantized, LinearClassifier, LinearRegressor, MatMulNBits, Normalizer, ParametricSoftplus, QuickGelu, Rsqrt, ScaledTanh, the four Simplified/Skip normalizations, TreeEnsembleClassifier.

## 5. How to add one operator

1. **Read the ONNX text of the operator for every opset you accept.** Write its edge cases down before the code.
2. **Kernel** in ndarray, only if section 2 has none. One generic body over the lane types.
3. **Name** in `lance-graph-onnx`, with the limit it holds, and a test there against a plain per-element reference.
4. **Field:** append to the END of `cheap_ops::drafts()` with `add(...)`. Never insert or reorder: a field's position is its address. Raise the version in **both** `registry()` and `hand_written()` (now 12). To replace a field, add the new one and list the old one in `RETIRED`.
5. **Guard** returns `K3`: `True`, `False`, or `Unknown` when a shape is not known. Never `True` on a guess.
6. **Attributes:** `free` = read by the function, `must` = required, `only(name, value, default)` = any other value refuses. An attribute you do not read must not be accepted silently.
7. **Oracle:** add `case(...)` lines at the END of `tools/gen_single_ops.py`. The random generator runs through the file, so a line in the middle changes every later fixture. Add `refused=True` cases for valid graphs you do not run.
8. **Prove the test can fail:** break the rule you just wrote, see red, restore from the commit. Assert that the edit really changed the file. We had several tests that passed with the rule removed.

Fixture data are generated or fetched, never copied from a model. Fetched files stay out of git.

## 6. Rules that cost us time

* `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_INCREMENTAL=0` on every cargo call. **One cargo at a time.** Watch `df -h /`.
* Lock files are not in git. An old local one keeps an old ndarray: `cargo update -p ndarray` in `crates/tract-harvest-probe`. The probe is its own workspace; the ndarray and OGAR checkouts must lie beside `lance-graph`.
* **SIMD only through `ndarray::simd`.** No intrinsics, no `cfg(target_arch)` outside `src/simd*.rs`. No Rayon.
* **No byte shuffles to compute something**, no scalar loop in a vector file, no `as i8` on unsigned bytes: `.claude/hooks/facet-stride-guard.sh --diff origin/master` in ndarray checks it.
* ndarray results must be bit-equal on AVX-512, AVX2, AVX, x86-64-v2, NEON and wasm. Fused multiply-add changes f32 results: accumulate in f64 or pin a digest per backend, as `UnaryFn` does.
* Miri runs **after** the merge on ndarray master with 20 minutes per test. Give exhaustive tests fewer cases under `cfg!(miri)` and keep every edge case (#481, #482).
* Performance claims need a measured number with the processor named, in ns or us.
* No model names in commits, PRs or files. No reasoning about licences in a public repository. Pull requests as drafts. No merge without Jan.
* Cheap helper agents may search, list and count. They do not decide and do not write kernels. Read every line you rely on yourself: a search that finds nothing proves nothing.

## 7. Done means

* ndarray: `cargo test`, `cargo clippy -- -D warnings`, the backend parity scripts for new kernels.
* `cargo test --release -p lance-graph-onnx` and clippy with `--all-targets`.
* In `crates/tract-harvest-probe`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release`.
* The PR says which attributes, types and opsets are refused.
* One line on EXO-655 per step: repository, branch, full SHA, operators added, operators still open.

## 8. What exists, for reference

| PR | What |
|---|---|
| lance-graph #2495, #2507 | Gemm, exact MatMul, row folds for LayerNorm and GELU |
| #2511 | Einsum |
| ndarray #475, #476; lance-graph #2519 | `UnaryFn`, `ReduceFn`, `tensor_ops`; 79 operators. **The best example to copy.** |
| lance-graph #2526 | every kernel the probe uses has a name in `lance-graph-onnx`; the guard |

**Open, not part of your task:** in a debug build `lance-graph-tflite`'s
`an_integer_graph_gives_the_same_codes_in_both_representations` fails on `main` (`shift 31 outside -31..=30`), and that
crate still calls ndarray directly in 22 lines. The probe cannot hold BF16 or F16 values yet.

**First step:** claim "ONNX remaining 38, step 0" on EXO-663, then open the draft PR for the carriers.
