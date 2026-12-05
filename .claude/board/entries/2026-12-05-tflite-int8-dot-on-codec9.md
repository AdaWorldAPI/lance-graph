# 2026-12-05 — TFLite int8 CONV_2D / FULLY_CONNECTED read as Codec9: one masked-dot pair, certified exact

**Status:** MEASURED (lab). **Crate:** `crates/lance-graph-tflite`. **D-id:** D-TFLP-LAB-1 (follow-up).

## What changed

- `kernels::Codec9` reads an int8 activation against its zero point: `x − zp` lies in −255..=255, which is the Codec9 value range (ndarray `codec9-closure-matrix.md`). It is held as a `u8` magnitude plus a positive plane, one bit per element.
- `Codec9::dot` is the TurboVec9 stored-SM9 scoring loop (ndarray `turbovec9-u9-substrate.md` § Handoff): `I32x16::dot4_u8_i8_add_masked` on the positive plane minus the same call on its complement, over the same magnitude bytes. The weights stay the model's own symmetric i8 (zero point 0, checked by `per_channel`). The sum is exact in i32.
- `conv2d_i8` and `fc_i8` now call it. In NHWC each filter row's valid taps are one contiguous run, so a conv row is one dot. A tap outside the image is not read, which is the same as a never-touched lane: magnitude 0, no plane bit.

## Measured

| gate | result |
|---|---|
| `codec9_dot_equals_the_reference_on_every_code_pair` (all 65 536 (x, zp) pairs × w ∈ {−128, −1, 1, 127}) | pass |
| `codec9_dot_handles_offsets_and_tails` (8 offsets × every length up to 300) | pass |
| `the_certified_plan_reproduces_the_reference_and_each_choice_is_load_bearing` (9 strata, LiteRT `BUILTIN_REF` oracle) | pass: 38/38 sites exact, output bit-identical on every stratum |
| Build | `target-cpu=native` (repo `.cargo/config.toml`), host has avx512bw |

Disables:
- D1 negative sum on the positive plane: unit tests red.
- D2 plane read without the bit offset: unit test red.
- D3 zero point dropped: unit tests red, and the end-to-end gate red (`tests/easyocr.rs:44`).
- D4 tail mask (`& run`): green, so inert. A tail chunk is copied into zeroed bytes, so plane bits past the run multiply a zero magnitude. The mask was removed instead of kept.

## Open

- No timing measured. The kernel is now the masked-dot form ndarray measured at ~1.3 ns per 64 dims for stored SM9. A per-site timing against the old scalar loop has not been run.
- The activation is encoded per operator (`Codec9::encode`). Keeping activations in Codec9 between operators, so the next op reads the planes directly, is not done.
- Padding as never touched is only implicit: CONV skips taps, and MAX/AVERAGE_POOL keep their own scalar skip. Moving pool onto `max_pm` and a touched-count divisor is not done.
- Reusing these planes as TurboVec9 stored-SM9 vectors (retrieval over recognizer features) is not done. TurboVec's own repo defines TurboVec9 as Codebook512 IDs; the stored-SM9 layout is still only ndarray's handoff proposal.
