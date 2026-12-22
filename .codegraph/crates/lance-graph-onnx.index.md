# lance-graph-onnx

crate: lance-graph-onnx
path: crates/lance-graph-onnx
workspace: member
digest: c5f3b33087ca0e28
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-mask-risc dev — crates/lance-graph-onnx/Cargo.toml:18 CONFIRMED
- dep lance-graph-r2il dev — crates/lance-graph-onnx/Cargo.toml:19 CONFIRMED
- dep lance-graph-relalg dev — crates/lance-graph-onnx/Cargo.toml:20 CONFIRMED
- dep ndarray normal — crates/lance-graph-onnx/Cargo.toml:13 CONFIRMED
- dep ogar-loco dev — crates/lance-graph-onnx/Cargo.toml:22 CONFIRMED

## Depended on by

- rdep lance-graph-tflite normal — crates/lance-graph-tflite/Cargo.toml:27 CONFIRMED
- rdep lance-graph-xlog dev — crates/lance-graph-xlog/Cargo.toml:27 CONFIRMED
- rdep tract-harvest-probe normal — crates/tract-harvest-probe/Cargo.toml:23 CONFIRMED

## Public items

- fn odd_table [pub] — crates/lance-graph-onnx/src/compare.rs:25 CONFIRMED
- fn identity_table [pub] — crates/lance-graph-onnx/src/compare.rs:39 CONFIRMED
- fn sqrt_table [pub] — crates/lance-graph-onnx/src/compare.rs:46 CONFIRMED
- struct Lanes9 [pub] — crates/lance-graph-onnx/src/compare.rs:52 CONFIRMED
- fn Lanes9::encode [pub] — crates/lance-graph-onnx/src/compare.rs:63 CONFIRMED
- fn Lanes9::mapped [pub] — crates/lance-graph-onnx/src/compare.rs:81 CONFIRMED
- fn Lanes9::code [pub] — crates/lance-graph-onnx/src/compare.rs:94 CONFIRMED
- struct Agreement [pub] — crates/lance-graph-onnx/src/compare.rs:106 CONFIRMED
- fn compare9 [pub] — crates/lance-graph-onnx/src/compare.rs:130 CONFIRMED
- struct MatchRates [pub] — crates/lance-graph-onnx/src/compare.rs:209 CONFIRMED
- fn exact_match_rates [pub] — crates/lance-graph-onnx/src/compare.rs:221 CONFIRMED
- fn signed_codes [pub] — crates/lance-graph-onnx/src/compare.rs:260 CONFIRMED
- mod bounded [pub] — crates/lance-graph-onnx/src/lib.rs:84 CONFIRMED
- mod compare [pub] — crates/lance-graph-onnx/src/lib.rs:97 CONFIRMED
- mod nn [pub] — crates/lance-graph-onnx/src/lib.rs:98 CONFIRMED
- fn mask_words [pub] — crates/lance-graph-onnx/src/lib.rs:125 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-onnx/src/lib.rs:134 CONFIRMED
- trait Ieee [pub] — crates/lance-graph-onnx/src/lib.rs:187 CONFIRMED
- trait Sealed [pub] — crates/lance-graph-onnx/src/lib.rs:200 CONFIRMED
- fn broadcastable [pub] — crates/lance-graph-onnx/src/lib.rs:210 CONFIRMED
- fn neg [pub] — crates/lance-graph-onnx/src/lib.rs:270 CONFIRMED
- struct ReduceSum [pub] — crates/lance-graph-onnx/src/lib.rs:280 CONFIRMED
- struct Reduced [pub] — crates/lance-graph-onnx/src/lib.rs:287 CONFIRMED
- fn ReduceSum::new [pub] — crates/lance-graph-onnx/src/lib.rs:295 CONFIRMED
- fn ReduceSum::sum_i32 [pub] — crates/lance-graph-onnx/src/lib.rs:327 CONFIRMED
- fn ReduceSum::sum_where_greater_i32 [pub] — crates/lance-graph-onnx/src/lib.rs:336 CONFIRMED
- struct Dense [pub] — crates/lance-graph-onnx/src/nn.rs:55 CONFIRMED
- enum Floats [pub] — crates/lance-graph-onnx/src/nn.rs:65 CONFIRMED
- fn Floats<'_>::len [pub] — crates/lance-graph-onnx/src/nn.rs:72 CONFIRMED
- fn Floats<'_>::is_empty [pub] — crates/lance-graph-onnx/src/nn.rs:80 CONFIRMED
- fn Floats<'_>::get [pub] — crates/lance-graph-onnx/src/nn.rs:88 CONFIRMED
- enum Layout [pub] — crates/lance-graph-onnx/src/nn.rs:98 CONFIRMED
- enum FilterLayout [pub] — crates/lance-graph-onnx/src/nn.rs:107 CONFIRMED
- enum NanPolicy [pub] — crates/lance-graph-onnx/src/nn.rs:122 CONFIRMED
- fn relu_scalar [pub] — crates/lance-graph-onnx/src/nn.rs:133 CONFIRMED
- fn relu [pub] — crates/lance-graph-onnx/src/nn.rs:155 CONFIRMED
- enum Activation [pub] — crates/lance-graph-onnx/src/nn.rs:161 CONFIRMED
- fn out_hw [pub] — crates/lance-graph-onnx/src/nn.rs:217 CONFIRMED
- struct Conv2d [pub] — crates/lance-graph-onnx/src/nn.rs:273 CONFIRMED
- fn conv2d [pub] — crates/lance-graph-onnx/src/nn.rs:303 CONFIRMED
- fn reduce_sum_f32 [pub] — crates/lance-graph-onnx/src/nn.rs:516 CONFIRMED
- fn reduce_mean_f32 [pub] — crates/lance-graph-onnx/src/nn.rs:529 CONFIRMED
- fn prelu [pub] — crates/lance-graph-onnx/src/nn.rs:547 CONFIRMED
- fn pad [pub] — crates/lance-graph-onnx/src/nn.rs:593 CONFIRMED
- enum PoolNan [pub] — crates/lance-graph-onnx/src/nn.rs:626 CONFIRMED
- struct MaxPool2d [pub] — crates/lance-graph-onnx/src/nn.rs:637 CONFIRMED
- fn max_pool2d [pub] — crates/lance-graph-onnx/src/nn.rs:651 CONFIRMED
- fn broadcast_pair [pub(crate)] — crates/lance-graph-onnx/src/nn.rs:694 CONFIRMED
- fn to_array [pub] — crates/lance-graph-onnx/src/nn.rs:730 CONFIRMED
- fn rsqrt_f32 [pub] — crates/lance-graph-onnx/src/nn_bounded.rs:28 CONFIRMED
- fn logistic_f32 [pub] — crates/lance-graph-onnx/src/nn_bounded.rs:38 CONFIRMED
- fn squared_difference_f32 [pub] — crates/lance-graph-onnx/src/nn_bounded.rs:54 CONFIRMED

## Imports from in-scope crates

- none

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n62["lance-graph-onnx"]
  n77["lance-graph-tflite"]
  n106["tract-harvest-probe"]
  n77 --> n62
  n106 --> n62
```
