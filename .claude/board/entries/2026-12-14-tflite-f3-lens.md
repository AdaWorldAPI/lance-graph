# D-TFLP-F3-1: TFLite float32 builtins as behaviour lens 0xFFFF_F301 (EXO-628, PR D)

**Date** 2026-12-14 · **Status** SHIPPED-IN-PR (draft) · **Crates** `crates/lance-graph-dt64`, `crates/lance-graph-tflite` (lab), census in `crates/lance-graph-r2il` · **Consumer** EXO-628

## What

The 17 float builtins certified in PR C (D-TFLP-BSV2-1) are registered as the hardcoded
behaviour lens `0xFFFF :: 0xF301` (`lance_graph_dt64::tflite`), concern range `0xF3__` =
TensorFlow family (plan `d-dt64-7-behaviour-addressing-registration-v1.md`, O7). `0xF300`
is not used: `tests/bind_store.rs` uses `0xFFFF_F300` as its unknown-lens fixture.
Position binds, labels alias (schema name and `Builtin` variant name); the builtin code is
evidence, not identity. Datatype belongs to the lens: an int8 lens would be another classid.
Arities: `2,2,2,2,2,1,1,1,1,2,2,3,1,2,2,4,2`.

`lance-graph-tflite::registered` routes execution through it: `RegisteredF32::admit_site`
and `admit_model` refuse `Unregistered` / `ArityMismatch`, and `run` executes only after
the whole subgraph 0 is admitted, with a hook that re-checks each site's word. Kernels are
unchanged. Census row `TFLITE_F32_LENS` added (CANONICAL).

## Evidence

- Blendshape V2: 182/182 sites admitted over 17 words; registered path 3484/3484 bit-exact.
- `tests/tflite.rs` (dt64): range, idempotent declare, arity per word, `AlgebraImmutable` on
  a changed vector, unique alias resolution, no alias under two positions (red on a
  deliberately duplicated alias), census row equals the live declaration.
- Unit tests in `registered.rs` (no fixtures): Tanh / MaxPool2d refused `Unregistered`,
  ADD with 3 inputs refused `ArityMismatch`.

## Datatype gate (2026-12-14, Codex P2 on #2385)

Admission checked only the builtin and the present-input count, so int8 DEQUANTIZE / ADD /
MUL / CONV_2D sites were admitted under the float32 lens. `admit_model` now calls
`admit_typed_site`: each present input against `F32_SIGNATURES` (by word position; `F16` for
DEQUANTIZE's input, `I32` for axes / perm / shape / slice bounds) and every output against
`F32`, refusing `DtypeMismatch { operand }` or `MissingTensor`. The signatures live in
`lance-graph-tflite::registered` next to the kernels that define them; a unit test pins each
signature's length to its word's DT64 arity. Can fire: int8 DEQUANTIZE / ADD / CONV_2D, an
int8 output, float axes, and a model-level int8 site at `(0, 1)` are refused (the model-level
test is red with the check removed from `admit_model`). Can stay silent: all 182 Blendshape V2
sites are still admitted and the registered path is still 3484/3484 bit-exact.

## Reference-lane gate (2026-12-14, CodeRabbit on #2385)

The lens is certified on LiteRT `BUILTIN_REF` only, but `RegisteredF32::run` executed whatever
`Prepared::config.math` held, so an `Improved` run would have passed as registered while
differing from the certified reference. `run` now refuses `NonReferenceMath { math }` before
any kernel; it reads the public `config` at run time, so a change after `Prepared::new` is
caught too. Test: the parity lane runs (`NEG 2 = -2`), `Improved` and `ImprovedSequentialSum`
set after construction are refused; red with the check disabled. The corpus test also asserts
52 scores per row before comparing. The reverse change is refused too (CodeRabbit follow-up): a
`Prepared` built with improved math forwards FP16 DEQUANTIZE sites at prepare time, which then
never reach the hook, so `run` refuses `ImprovedPreparation { skipped }` whenever
`skipped_ops() != 0`, even with `config.math` set back to parity (test red with the check
disabled; a parity-prepared DEQUANTIZE runs and gives 1.0).

## OPEN

- Plan Q1 (OGAR mint versus DT64 registration) not reconciled.
- The D-DT64-7 gate "when a TFLite surface lands" is undefined.
- Plan Q2 (a model graph as a registered method) open: no class or method registered.
- `resolve_algebra` does not detect a swap of two equal-arity words (known finding).

## Not done

No ONNX (`F2__`) word sharing claimed; no int8 lens; WHILE bodies are not admitted; no class
or method registered; the lab crate stays excluded from the workspace.
