# lance-graph-tflite

crate: lance-graph-tflite
path: crates/lance-graph-tflite
workspace: excluded
digest: dbae9b7eb1445ffd
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal — crates/lance-graph-tflite/Cargo.toml:26 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-tflite/Cargo.toml:28 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-tflite/Cargo.toml:29 CONFIRMED
- dep lance-graph-onnx normal — crates/lance-graph-tflite/Cargo.toml:27 CONFIRMED
- dep ndarray normal — crates/lance-graph-tflite/Cargo.toml:25 CONFIRMED
- dep serde_json normal — crates/lance-graph-tflite/Cargo.toml:30 CONFIRMED

## Depended on by


## Public items

- const LANES [pub] — crates/lance-graph-tflite/src/certify.rs:50 CONFIRMED
- const TOLERANCE_CODES [pub] — crates/lance-graph-tflite/src/certify.rs:52 CONFIRMED
- const TOLERANCE_F32 [pub] — crates/lance-graph-tflite/src/certify.rs:54 CONFIRMED
- struct Tally [pub] — crates/lance-graph-tflite/src/certify.rs:58 CONFIRMED
- fn Tally::level [pub] — crates/lance-graph-tflite/src/certify.rs:77 CONFIRMED
- fn compare [pub] — crates/lance-graph-tflite/src/certify.rs:98 CONFIRMED
- struct SiteRegister [pub] — crates/lance-graph-tflite/src/certify.rs:164 CONFIRMED
- fn SiteRegister::new [pub] — crates/lance-graph-tflite/src/certify.rs:177 CONFIRMED
- fn SiteRegister::record [pub] — crates/lance-graph-tflite/src/certify.rs:209 CONFIRMED
- fn SiteRegister::certify [pub] — crates/lance-graph-tflite/src/certify.rs:229 CONFIRMED
- fn SiteRegister::word [pub] — crates/lance-graph-tflite/src/certify.rs:237 CONFIRMED
- fn SiteRegister::tally [pub] — crates/lance-graph-tflite/src/certify.rs:243 CONFIRMED
- fn SiteRegister::judged [pub] — crates/lance-graph-tflite/src/certify.rs:249 CONFIRMED
- fn SiteRegister::level [pub] — crates/lance-graph-tflite/src/certify.rs:255 CONFIRMED
- fn SiteRegister::filter [pub] — crates/lance-graph-tflite/src/certify.rs:263 CONFIRMED
- fn SiteRegister::certified [pub] — crates/lance-graph-tflite/src/certify.rs:278 CONFIRMED
- fn SiteRegister::exact [pub] — crates/lance-graph-tflite/src/certify.rs:284 CONFIRMED
- struct Stratum [pub] — crates/lance-graph-tflite/src/certify.rs:290 CONFIRMED
- fn observable_outputs [pub] — crates/lance-graph-tflite/src/certify.rs:299 CONFIRMED
- fn certify_sites [pub] — crates/lance-graph-tflite/src/certify.rs:357 CONFIRMED
- fn plan [pub] — crates/lance-graph-tflite/src/certify.rs:411 CONFIRMED
- fn plan_resident [pub] — crates/lance-graph-tflite/src/certify.rs:424 CONFIRMED
- fn run_plan [pub] — crates/lance-graph-tflite/src/certify.rs:441 CONFIRMED
- fn run_plan_counted [pub] — crates/lance-graph-tflite/src/certify.rs:449 CONFIRMED
- fn graph_output [pub] — crates/lance-graph-tflite/src/certify.rs:472 CONFIRMED
- fn intervene [pub] — crates/lance-graph-tflite/src/certify.rs:482 CONFIRMED
- fn is_code [pub] — crates/lance-graph-tflite/src/certify.rs:523 CONFIRMED
- const CHARSET [pub] — crates/lance-graph-tflite/src/easyocr.rs:16 CONFIRMED
- const HEIGHT [pub] — crates/lance-graph-tflite/src/easyocr.rs:19 CONFIRMED
- const WIDTH [pub] — crates/lance-graph-tflite/src/easyocr.rs:20 CONFIRMED
- fn read_pgm [pub] — crates/lance-graph-tflite/src/easyocr.rs:26 CONFIRMED
- fn resize_h64 [pub] — crates/lance-graph-tflite/src/easyocr.rs:60 CONFIRMED
- fn window [pub] — crates/lance-graph-tflite/src/easyocr.rs:92 CONFIRMED
- fn preprocess [pub] — crates/lance-graph-tflite/src/easyocr.rs:107 CONFIRMED
- fn window_starts [pub] — crates/lance-graph-tflite/src/easyocr.rs:119 CONFIRMED
- fn step_centre [pub] — crates/lance-graph-tflite/src/easyocr.rs:141 CONFIRMED
- fn stitch [pub] — crates/lance-graph-tflite/src/easyocr.rs:149 CONFIRMED
- fn best_classes [pub] — crates/lance-graph-tflite/src/easyocr.rs:171 CONFIRMED
- fn ctc_collapse [pub] — crates/lance-graph-tflite/src/easyocr.rs:188 CONFIRMED
- fn recognize_line [pub] — crates/lance-graph-tflite/src/easyocr.rs:209 CONFIRMED
- struct CertifiedPlan [pub] — crates/lance-graph-tflite/src/easyocr.rs:243 CONFIRMED
- fn ctc_decode [pub] — crates/lance-graph-tflite/src/easyocr.rs:270 CONFIRMED
- const MAX_TRIPS [pub] — crates/lance-graph-tflite/src/exec.rs:13 CONFIRMED
- type Site [pub] — crates/lance-graph-tflite/src/exec.rs:16 CONFIRMED
- trait Hook [pub] — crates/lance-graph-tflite/src/exec.rs:19 CONFIRMED
- struct Reference [pub] — crates/lance-graph-tflite/src/exec.rs:43 CONFIRMED
- struct Prepared [pub] — crates/lance-graph-tflite/src/exec.rs:47 CONFIRMED
- fn Prepared<'m>::new [pub] — crates/lance-graph-tflite/src/exec.rs:61 CONFIRMED
- fn Prepared<'m>::skipped_ops [pub] — crates/lance-graph-tflite/src/exec.rs:121 CONFIRMED
- fn Prepared<'m>::run [pub] — crates/lance-graph-tflite/src/exec.rs:130 CONFIRMED
- fn Prepared<'m>::infer [pub] — crates/lance-graph-tflite/src/exec.rs:149 CONFIRMED
- fn Prepared<'m>::eval_site [pub] — crates/lance-graph-tflite/src/exec.rs:201 CONFIRMED
- enum FbError [pub] — crates/lance-graph-tflite/src/fb.rs:11 CONFIRMED
- struct Buf [pub] — crates/lance-graph-tflite/src/fb.rs:28 CONFIRMED
- fn Buf<'a>::u8 [pub] — crates/lance-graph-tflite/src/fb.rs:37 CONFIRMED
- fn Buf<'a>::u16 [pub] — crates/lance-graph-tflite/src/fb.rs:41 CONFIRMED
- fn Buf<'a>::u32 [pub] — crates/lance-graph-tflite/src/fb.rs:47 CONFIRMED
- fn Buf<'a>::i32 [pub] — crates/lance-graph-tflite/src/fb.rs:53 CONFIRMED
- fn Buf<'a>::u64 [pub] — crates/lance-graph-tflite/src/fb.rs:57 CONFIRMED
- fn Buf<'a>::root [pub] — crates/lance-graph-tflite/src/fb.rs:71 CONFIRMED
- struct Table [pub] — crates/lance-graph-tflite/src/fb.rs:79 CONFIRMED
- fn Table<'a>::u8_or [pub] — crates/lance-graph-tflite/src/fb.rs:116 CONFIRMED
- fn Table<'a>::i8_or [pub] — crates/lance-graph-tflite/src/fb.rs:120 CONFIRMED
- fn Table<'a>::bool_or [pub] — crates/lance-graph-tflite/src/fb.rs:124 CONFIRMED
- fn Table<'a>::i32_or [pub] — crates/lance-graph-tflite/src/fb.rs:128 CONFIRMED
- fn Table<'a>::u32_or [pub] — crates/lance-graph-tflite/src/fb.rs:132 CONFIRMED
- fn Table<'a>::u64_or [pub] — crates/lance-graph-tflite/src/fb.rs:136 CONFIRMED
- fn Table<'a>::table [pub] — crates/lance-graph-tflite/src/fb.rs:141 CONFIRMED
- fn Table<'a>::bytes [pub] — crates/lance-graph-tflite/src/fb.rs:161 CONFIRMED
- fn Table<'a>::string [pub] — crates/lance-graph-tflite/src/fb.rs:169 CONFIRMED
- fn Table<'a>::i32s [pub] — crates/lance-graph-tflite/src/fb.rs:192 CONFIRMED
- fn Table<'a>::f32s [pub] — crates/lance-graph-tflite/src/fb.rs:196 CONFIRMED
- fn Table<'a>::i64s [pub] — crates/lance-graph-tflite/src/fb.rs:201 CONFIRMED
- fn Table<'a>::tables [pub] — crates/lance-graph-tflite/src/fb.rs:220 CONFIRMED
- fn Table<'a>::has [pub] — crates/lance-graph-tflite/src/fb.rs:233 CONFIRMED
- fn load_stratum [pub] — crates/lance-graph-tflite/src/fixtures.rs:14 CONFIRMED
- fn strata_dirs [pub] — crates/lance-graph-tflite/src/fixtures.rs:67 CONFIRMED
- fn eval [pub] — crates/lance-graph-tflite/src/improved.rs:125 CONFIRMED
- fn conv2d [pub] — crates/lance-graph-tflite/src/improved.rs:196 CONFIRMED
- fn depthwise [pub] — crates/lance-graph-tflite/src/improved.rs:241 CONFIRMED
- fn reduce [pub] — crates/lance-graph-tflite/src/improved.rs:291 CONFIRMED
- fn rsqrt [pub] — crates/lance-graph-tflite/src/improved.rs:303 CONFIRMED
- fn squared_difference [pub] — crates/lance-graph-tflite/src/improved.rs:320 CONFIRMED
- fn logistic [pub] — crates/lance-graph-tflite/src/improved.rs:330 CONFIRMED
- fn relu [pub] — crates/lance-graph-tflite/src/improved.rs:341 CONFIRMED
- fn prelu [pub] — crates/lance-graph-tflite/src/improved.rs:349 CONFIRMED
- fn pad [pub] — crates/lance-graph-tflite/src/improved.rs:356 CONFIRMED
- fn max_pool [pub] — crates/lance-graph-tflite/src/improved.rs:380 CONFIRMED
- enum Rounding [pub] — crates/lance-graph-tflite/src/kernels.rs:23 CONFIRMED
- enum Math [pub] — crates/lance-graph-tflite/src/kernels.rs:30 CONFIRMED
- fn Math::is_improved [pub] — crates/lance-graph-tflite/src/kernels.rs:48 CONFIRMED
- struct Config [pub] — crates/lance-graph-tflite/src/kernels.rs:55 CONFIRMED
- fn Config::parity [pub] — crates/lance-graph-tflite/src/kernels.rs:63 CONFIRMED
- fn Rounding::mbqm [pub] — crates/lance-graph-tflite/src/kernels.rs:74 CONFIRMED
- fn Rounding::mbqm_small [pub] — crates/lance-graph-tflite/src/kernels.rs:84 CONFIRMED
- struct Operand [pub] — crates/lance-graph-tflite/src/kernels.rs:99 CONFIRMED
- fn q1 [pub] — crates/lance-graph-tflite/src/kernels.rs:105 CONFIRMED
- fn quantize_small [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:120 CONFIRMED
- fn act_range [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:129 CONFIRMED
- fn clamp_f32 [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:137 CONFIRMED
- fn broadcast [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:145 CONFIRMED
- fn binary_indices [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:192 CONFIRMED
- fn axis [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:208 CONFIRMED
- fn pad_dim [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:219 CONFIRMED
- fn quantize [pub] — crates/lance-graph-tflite/src/kernels.rs:244 CONFIRMED
- fn dequantize [pub] — crates/lance-graph-tflite/src/kernels.rs:287 CONFIRMED
- fn add_sub_i8 [pub] — crates/lance-graph-tflite/src/kernels.rs:316 CONFIRMED
- fn mul_i8 [pub] — crates/lance-graph-tflite/src/kernels.rs:356 CONFIRMED
- fn per_channel [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:380 CONFIRMED
- fn bias_i32 [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:413 CONFIRMED
- fn conv2d_i8 [pub] — crates/lance-graph-tflite/src/kernels.rs:431 CONFIRMED
- fn pool_i8 [pub] — crates/lance-graph-tflite/src/kernels.rs:506 CONFIRMED
- fn fc_shape [pub(crate)] — crates/lance-graph-tflite/src/kernels.rs:568 CONFIRMED
- fn fc_i8 [pub] — crates/lance-graph-tflite/src/kernels.rs:593 CONFIRMED
- fn fc_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:637 CONFIRMED
- fn arith [pub] — crates/lance-graph-tflite/src/kernels.rs:669 CONFIRMED
- fn arith_f32_ext [pub] — crates/lance-graph-tflite/src/kernels.rs:729 CONFIRMED
- fn unary_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:754 CONFIRMED
- fn reduce_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:776 CONFIRMED
- fn conv2d_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:835 CONFIRMED
- fn depthwise_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:906 CONFIRMED
- fn relu [pub] — crates/lance-graph-tflite/src/kernels.rs:974 CONFIRMED
- fn prelu [pub] — crates/lance-graph-tflite/src/kernels.rs:986 CONFIRMED
- fn pad [pub] — crates/lance-graph-tflite/src/kernels.rs:1012 CONFIRMED
- fn pool_f32 [pub] — crates/lance-graph-tflite/src/kernels.rs:1047 CONFIRMED
- fn logistic [pub] — crates/lance-graph-tflite/src/kernels.rs:1100 CONFIRMED
- fn tanh [pub] — crates/lance-graph-tflite/src/kernels.rs:1123 CONFIRMED
- fn less [pub] — crates/lance-graph-tflite/src/kernels.rs:1131 CONFIRMED
- fn transpose [pub] — crates/lance-graph-tflite/src/kernels.rs:1169 CONFIRMED
- fn reshape [pub] — crates/lance-graph-tflite/src/kernels.rs:1187 CONFIRMED
- fn reverse [pub] — crates/lance-graph-tflite/src/kernels.rs:1211 CONFIRMED
- fn strided_slice [pub] — crates/lance-graph-tflite/src/kernels.rs:1229 CONFIRMED
- fn slice [pub] — crates/lance-graph-tflite/src/kernels.rs:1315 CONFIRMED
- fn concatenation [pub] — crates/lance-graph-tflite/src/kernels.rs:1344 CONFIRMED
- fn split [pub] — crates/lance-graph-tflite/src/kernels.rs:1380 CONFIRMED
- fn pack [pub] — crates/lance-graph-tflite/src/kernels.rs:1407 CONFIRMED
- fn gather [pub] — crates/lance-graph-tflite/src/kernels.rs:1430 CONFIRMED
- fn eval [pub] — crates/lance-graph-tflite/src/kernels.rs:1457 CONFIRMED
- fn reduce_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:190 CONFIRMED
- fn squared_difference_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:238 CONFIRMED
- fn div_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:272 CONFIRMED
- fn sqrt_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:311 CONFIRMED
- fn rsqrt_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:331 CONFIRMED
- fn logistic_i8 [pub] — crates/lance-graph-tflite/src/kernels_i8.rs:362 CONFIRMED
- enum Lane [pub] — crates/lance-graph-tflite/src/lanes.rs:46 CONFIRMED
- const Lane::ALL [pub] — crates/lance-graph-tflite/src/lanes.rs:57 CONFIRMED
- fn Lane::w [pub] — crates/lance-graph-tflite/src/lanes.rs:69 CONFIRMED
- fn Lane::rounding [pub] — crates/lance-graph-tflite/src/lanes.rs:75 CONFIRMED
- fn Lane::is_resident [pub] — crates/lance-graph-tflite/src/lanes.rs:86 CONFIRMED
- struct LutStats [pub] — crates/lance-graph-tflite/src/lanes.rs:422 CONFIRMED
- struct LaneHook [pub] — crates/lance-graph-tflite/src/lanes.rs:432 CONFIRMED
- fn LaneHook::new [pub] — crates/lance-graph-tflite/src/lanes.rs:445 CONFIRMED
- mod certify [pub] — crates/lance-graph-tflite/src/lib.rs:17 CONFIRMED
- mod easyocr [pub] — crates/lance-graph-tflite/src/lib.rs:18 CONFIRMED
- mod exec [pub] — crates/lance-graph-tflite/src/lib.rs:19 CONFIRMED
- mod fb [pub] — crates/lance-graph-tflite/src/lib.rs:20 CONFIRMED
- mod fixtures [pub] — crates/lance-graph-tflite/src/lib.rs:21 CONFIRMED
- mod improved [pub] — crates/lance-graph-tflite/src/lib.rs:22 CONFIRMED
- mod kernels [pub] — crates/lance-graph-tflite/src/lib.rs:23 CONFIRMED
- mod kernels_i8 [pub] — crates/lance-graph-tflite/src/lib.rs:24 CONFIRMED
- mod lanes [pub] — crates/lance-graph-tflite/src/lib.rs:25 CONFIRMED
- mod model [pub] — crates/lance-graph-tflite/src/lib.rs:26 CONFIRMED
- mod registered [pub] — crates/lance-graph-tflite/src/lib.rs:27 CONFIRMED
- mod resident [pub] — crates/lance-graph-tflite/src/lib.rs:28 CONFIRMED
- mod value [pub] — crates/lance-graph-tflite/src/lib.rs:29 CONFIRMED
- const FILE_ID [pub] — crates/lance-graph-tflite/src/model.rs:14 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-tflite/src/model.rs:18 CONFIRMED
- enum Builtin [pub] — crates/lance-graph-tflite/src/model.rs:53 CONFIRMED
- fn Builtin::code [pub] — crates/lance-graph-tflite/src/model.rs:94 CONFIRMED
- const Builtin::ALL [pub] — crates/lance-graph-tflite/src/model.rs:132 CONFIRMED
- enum DType [pub] — crates/lance-graph-tflite/src/model.rs:175 CONFIRMED
- struct Quant [pub] — crates/lance-graph-tflite/src/model.rs:202 CONFIRMED
- struct Tensor [pub] — crates/lance-graph-tflite/src/model.rs:209 CONFIRMED
- enum Padding [pub] — crates/lance-graph-tflite/src/model.rs:220 CONFIRMED
- enum Act [pub] — crates/lance-graph-tflite/src/model.rs:227 CONFIRMED
- enum Options [pub] — crates/lance-graph-tflite/src/model.rs:234 CONFIRMED
- struct Op [pub] — crates/lance-graph-tflite/src/model.rs:291 CONFIRMED
- struct Subgraph [pub] — crates/lance-graph-tflite/src/model.rs:301 CONFIRMED
- struct Model [pub] — crates/lance-graph-tflite/src/model.rs:310 CONFIRMED
- fn Model<'_>::constant [pub] — crates/lance-graph-tflite/src/model.rs:318 CONFIRMED
- const NONE [pub] — crates/lance-graph-tflite/src/model.rs:360 CONFIRMED
- const CONV2D [pub] — crates/lance-graph-tflite/src/model.rs:361 CONFIRMED
- const POOL2D [pub] — crates/lance-graph-tflite/src/model.rs:362 CONFIRMED
- const FULLY_CONNECTED [pub] — crates/lance-graph-tflite/src/model.rs:363 CONFIRMED
- const CONCATENATION [pub] — crates/lance-graph-tflite/src/model.rs:364 CONFIRMED
- const ADD [pub] — crates/lance-graph-tflite/src/model.rs:365 CONFIRMED
- const RESHAPE [pub] — crates/lance-graph-tflite/src/model.rs:366 CONFIRMED
- const MUL [pub] — crates/lance-graph-tflite/src/model.rs:367 CONFIRMED
- const GATHER [pub] — crates/lance-graph-tflite/src/model.rs:368 CONFIRMED
- const TRANSPOSE [pub] — crates/lance-graph-tflite/src/model.rs:369 CONFIRMED
- const SUB [pub] — crates/lance-graph-tflite/src/model.rs:370 CONFIRMED
- const STRIDED_SLICE [pub] — crates/lance-graph-tflite/src/model.rs:371 CONFIRMED
- const SPLIT [pub] — crates/lance-graph-tflite/src/model.rs:372 CONFIRMED
- const DEQUANTIZE [pub] — crates/lance-graph-tflite/src/model.rs:373 CONFIRMED
- const LESS [pub] — crates/lance-graph-tflite/src/model.rs:374 CONFIRMED
- const SLICE [pub] — crates/lance-graph-tflite/src/model.rs:375 CONFIRMED
- const PACK [pub] — crates/lance-graph-tflite/src/model.rs:376 CONFIRMED
- const REVERSE_V2 [pub] — crates/lance-graph-tflite/src/model.rs:377 CONFIRMED
- const QUANTIZE [pub] — crates/lance-graph-tflite/src/model.rs:378 CONFIRMED
- const WHILE [pub] — crates/lance-graph-tflite/src/model.rs:379 CONFIRMED
- truncated (261 total), see symbols.tsv

## Imports from in-scope crates

### causal-edge
- use causal_edge::edge::CausalEdge64 — crates/lance-graph-tflite/src/certify.rs:39 CONFIRMED
- use causal_edge::edge::InferenceType — crates/lance-graph-tflite/src/certify.rs:39 CONFIRMED
- use causal_edge::layout::SPARE_MASK — crates/lance-graph-tflite/src/certify.rs:40 CONFIRMED
- use causal_edge::layout::SPARE_SHIFT — crates/lance-graph-tflite/src/certify.rs:40 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::epistemic_state5::Certification3 — crates/lance-graph-tflite/src/certify.rs:41 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen — crates/lance-graph-tflite/src/certify.rs:41 CONFIRMED
- use lance_graph_contract::epistemic_state5::EpistemicState5 — crates/lance-graph-tflite/src/certify.rs:41 CONFIRMED
- use lance_graph_contract::epistemic_state5::Topology2 — crates/lance-graph-tflite/src/certify.rs:41 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::tflite::TFLITE_F32_LENS — crates/lance-graph-tflite/src/registered.rs:20 CONFIRMED
- use lance_graph_dt64::tflite::declare_tflite_f32 — crates/lance-graph-tflite/src/registered.rs:20 CONFIRMED
- use lance_graph_dt64::tflite::position_of_builtin — crates/lance-graph-tflite/src/registered.rs:20 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-tflite/src/registered.rs:21 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-tflite/src/registered.rs:21 CONFIRMED
### lance-graph-onnx
- use lance_graph_onnx::bounded — crates/lance-graph-tflite/src/improved.rs:68 CONFIRMED
- use lance_graph_onnx::nn — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::Activation — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::Conv2d — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::Dense — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::FilterLayout — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::Floats — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::Layout — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::MaxPool2d — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::NanPolicy — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- use lance_graph_onnx::nn::PoolNan — crates/lance-graph-tflite/src/improved.rs:70 CONFIRMED
- pub-use lance_graph_onnx::nn::Floats as F32Src — crates/lance-graph-tflite/src/value.rs:37 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch mask-risc quarantines graph_hop gather [CONFIRMED] validation=OK — crates/lance-graph-mask-risc/Cargo.toml:31 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n62["lance-graph-onnx"]
  n77["lance-graph-tflite"]
  n77 --> n3
  n77 --> n46
  n77 --> n49
  n77 --> n62
```
