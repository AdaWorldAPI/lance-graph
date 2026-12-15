# Finding: coded-substrate census of the face models, output contract and EWA (research only)

**Date:** 2026-12-15 · **Status:** OPEN — research and knowledge transfer; nothing implemented · **Coordination:** numerics EXO-630 / EXO-631, architecture EXO-152, consumer boundary EXO-640 · **Companions:** `2026-12-14-coresearch-face-bundle-u8-substrate.md` (the measured widths), `2026-12-15-tflite-to-dr-borrow-all-mapping.md` (reconciled G1–G5).

## Invariant applied (DECISION, operator, 2026-12-15; EXO-630)

- Every tanh-related operation goes through the admitted LUT8 / LUT9 / LUT[a,b] substrate, never a Fisher-z roundtrip to float.
- Preserve u8 magnitude plus canonical Codec9 polarity / presence, calibrated LUT domain identity, widened multiplication and accumulation, and at most one rounding per admitted result.
- FACET STRIDE comes before GEMM. DR `borrow_all` is the access shape. DT64 / F### is the sole behaviour authority.
- Coded nonlinear values are never linear operands.

## Method

An Opus subagent read the ndarray checkout that lance-graph-tflite resolves (`d06a8d4`): `codec9`, `simd::lut9`, `abakus/pm.rs` in full, codec8, and `splat3d`. It also read the board entries above, and counted operators in the three fixture models, whose SHA-256s match the oracle pins. The full report is in the session scratchpad. Rows marked VERIFIED were re-read by the orchestrator.

## Operator census (classes: 1 direct LUT · 2 LUT[a,b] · 3 integer arithmetic · 4 widened PmMac · 5 normalisation / coordinate reinterpretation · 6 missing primitive)

**What the models contain:**
- Detector 164 ops, landmarks 471, Blendshape 182, using exactly 22 operator types.
- **No TANH op.** The only tanh-related op is LOGISTIC: `tongue_out` in landmarks, and the 52 scores in Blendshape.

**By class:**
- **Class 4:** Conv2d / DepthwiseConv2d, over the exact `PmMac` (`pm.rs:1082-1201`). The single rounding is the requant (VERIFIED `resident.rs:296`).
- **Class 3:** Add, Sub, Neg, MaxPool and Relu, via the `*_pm` functions and the requant clamp.
- **Class 5:** Pad, Reshape, Transpose, StridedSlice, Concat, the Dequantize bake and the constant MUL.
- **Logistic:** LUT9 (class 1, passes at clip 6–6.5) or the boundary table on the accumulator (class 6 as an operator; measured 0.00098, the half-step optimum).
- **Class 2 (LUT[a,b]) has no customer** while activations stay linear Codec9: every binary op acts on linear codes, and Logistic is unary. This is an inference from the census.
- **Class 6, genuinely missing primitives:**
  - **No lane wider than 9 bits** (VERIFIED earlier this session; `abakus` and `codec9` read). The measured need is 12–14 bits in the landmark stem and 13 at the Blendshape entry; only a two-digit split in a scratch probe delivers it today.
  - **A boundary-table operator.** `lut9` takes a u8 magnitude.
  - **Correctly rounded integer a/√b as a named operator.** The pieces exist: `PowerSums`, `isqrt`, `div_round`.
  - **Requant epilogues** as named surfaces: per-sign for PReLU, and the common one, still inline.
  - **A named depthwise surface.** `PmMac` covers it numerically.
  - **A vector form of the one Div.**
- **No coded path runs these models today:** `resident.rs` reads int8 operands and requantizes to the int8 range (VERIFIED `resident.rs:272-296`), and the face models are FP16 / f32. Every width figure comes from scratch probes.

## Output contract

- **Blendshape:**
  - The boundary-table output code gives score = (1 + t/255)/2, affine in the score, so a renderer can use it as a linear weight.
  - A never-touched lane decodes to NaN and means "no coefficient", never 0.5.
  - The head adds 0.00098 (Codec9) or 0.00196 (u8). The binding error is upstream: 0.033–0.054 end to end even at W16A16, from crop shifts (CLAIMED, parent session).
- **Landmarks, resolution:**
  - One u8 code is 1 px over the 256 px crop, 0.25 px over a 64 px tile, and 1/16 px over a 16 px splat tile.
  - The measured exit (P15) costs 0.14–0.25 px as u8 / 9-bit against 0.001 px as an i32 accumulator.
- **Landmarks, local frames:**
  - **Existing:** `Morton8x8` (a 256×256 integer grid with no fractional part) and lab `hhtl16.rs`, which addresses relation bits, not pixels.
  - **Plan text only:** `TileLocalFrame` and `I16LocalTile` (the ndarray 3DGS plan; not found in ndarray `src`).
  - **Open:** the crop-to-image affine, and the frame of z.

## EWA (ndarray `splat3d`, read as prior mathematical work; its F32x16 form is not production authorisation)

The current f32 forms are in `project.rs:467-521`, `raster.rs:142-175` and `tile.rs:139,154`. No step is covered by the coded substrate as it stands:
- **Quadratic form q:** exact products and sums exist, but the conic spans orders of magnitude between splats, so one shared scale cannot hold it. A per-splat scale is open.
- **exp(−q/2):** `lut9` cannot carry it, because it requires an odd table with `table[0] == 0`. A `lut_u8` / `LookupU16` / boundary table would stand in; open.
- **Compositing:** the exact pieces exist (`mul_pm`, `PmMacWide`), but:
  - there is no per-lane u8×u8/255 rounding primitive;
  - T needs one rounding per splat (kept exact, it grows 8 bits per splat), so whether each T update is an admitted result is for EXO-630 / 631 to decide;
  - the f32 early-out at T < 1e-4 is below the smallest u8 step.
- **Comment mismatch in ndarray (not changed here):** `raster.rs:151` says "inside 3σ ellipse (power ≤ 0)", but `power = −0.5·q` is never positive for a positive-definite conic. The 3σ cutoff therefore comes only from the tile bounding box (VERIFIED `raster.rs:145-154`).

## Q2 BodyHelix: existing rendering references (read only; no implementation authorised)

**Source.** Q2 at `349c498b`, `cockpit/src/BodyHelix.tsx` (861 lines) and `cockpit/src/BodyHelix2.tsx` (924 lines), both read in full. BodyHelix2 is a verbatim fork. It differs in where the bake comes from (`/api/bake/v4`) and in server LOD, which is forced off. Decode and shading are shared (BodyHelix2 `:6-12`). Line references below are to BodyHelix2.

### Six categories, as BodyHelix separates them

1. **Canonical geometry.**
   - Wire ver ≤ 7: an F16 position per vertex, a u32 triangle index and a u32 concept row (`:276-281`).
   - Wire ver 8: only an F16 height and a u8 kind per vertex. Position is derived from the radix address (`x0 + col·dx`, `zrow[row]`), and the index from the grid loop: *"connectedness IS the address structure"* (`:142-149, :183-199, :241-250`).
   - Ver 8 is the reference for geometry as an address plus a minimal residual, never a stored mesh.
2. **Normalised local displacement.**
   - BodyHelix has none at run time. The CurveRuler residue is baked into the positions at bake time (`:406-411`).
   - The per-concept clamp (median centre + p95 × 1.8, `:343-378`) repairs the display. It is not a representation.
   - For faces, this category is the landmark residual against canonical geometry in a local frame. Still OPEN (see Output contract, local frames).
3. **Signed360 orientation.**
   - Six bytes per vertex, place-coupled to the HHTL address (`:100-106`), decoded once at load into an int8 normal (`:328-340`).
   - Ver 8 derives the normal instead, with a central-difference gradient (`:200-216`).
   - BodyHelix therefore has both a carried orientation and a derived one.
   - Its own shader note says the geo bake's rim is bimodal (77 % |n.y| ≈ 0 / 23 % ≈ 1, `:416-420`), so Signed360 is not a continuous slope carrier on every bake.
4. **Expression coefficients.**
   - BodyHelix has none; every bake is static.
   - On the face side these are the 52 Blendshape codes, affine in the score (Output contract above).
   - The three models read here carry no displacement basis to apply them to. A basis would be consumer configuration.
5. **Resident appearance.** Decoded once, uploaded as normalised `Uint8` attributes, never recomputed per frame. Three sources:
   - a ver-7 RGB drape (`:316-327`);
   - a concept tint hashed from the row (`:77-88`);
   - ver 8 `palette[kind]` × the CurveRuler residue `mix17`, an exact 64-bit integer mix, stride 4 over 17 (`:150-159, :217-240`).
6. **Rendering laws.**
   - Gouraud vertex shading from the int8 normal, with a trivial fragment shader (`:443-468`).
   - Visibility by rebuilding the index, never by discard (`:533-558`).
   - On-demand redraw and adaptive DPR (`:657-664`).
   - BodyHelix2 holds the law fixed across the v3 and v4 bakes so that *"any visible difference is the BAKE, never the viewer"* (`:9-12`). That is the separation this census needs: a rendering law is a fixed function of the coded record, never part of it.

### Gouraud and EWA are two realizations of one coded geometry

- **Gouraud (BodyHelix):** lights each vertex from the orientation code over the triangle index; the rasterizer interpolates.
- **EWA (ndarray `splat3d`):** evaluates a per-splat conic over projected Gaussians.
- Neither is a canonical representation. Both read the same record: geometry, orientation, appearance and coefficients. An EXO-630 decision on the canonical codes binds both; their tables and roundings are per-law decisions (see EWA above).
- In BodyHelix, codes cross into float at the GPU attribute: normalised i8 / u8 is read as float in the shader. Whether a coded realization of the shade term is wanted (for example a shade LUT over the orientation code) is OPEN for EXO-630.

### EXO-630 conflict in the reference (recorded, not adopted)

- BodyHelix decodes `rim.end` through a 256-entry r-LUT.
- It builds that table by a 40-step float bisection that inverts `atanh(r)·4 + γ(r² − ln17)` over the HXFL RollingFloor (`:114-132, :303-310`). Per vertex it then evaluates `sqrt` and `sin` / `cos` in float (`:331-340`).
- That is a Fisher-z roundtrip through float, which the strict EXO-630 invariant forbids.
- The *shape* is admissible: one 256-entry table indexed by a u8 code. Under EXO-630 that table is the calibrated domain identity itself (LUT8), carried as data, and `atanh` / `tanh` are never evaluated.
- The per-vertex trigonometry is a separate open question: azimuth and polar into a normal code, a LUT[a,b] candidate.
- The reference records prior art. It does not authorise production.

### Can sparse expression changes drive native strided deformation? (research; nothing measured)

BodyHelix decodes the whole surface into flat `Float32Array` / `Int8Array` / `Uint8Array` buffers (`:312-315`). That is acceptable only because its bakes are static. Re-decoding per frame would be exactly the whole-surface tensor reconstruction to avoid. Three shapes:

- **(a) Per frame, materialize the deformed surface:** `canonical + Σ c_k·D_k`. This rebuilds the surface as a tensor object. Rejected shape.
- **(b) Incremental strided update.** Only the changed coefficients contribute (Δc_k ≠ 0). Each D_k has local vertex support, so the update is one strided `axpy` per changed coefficient over its support, on FACET STRIDE lanes (x, y, z, as SoA lanes or at stride 3), the `vsadd` / `vsmul` shape.
  - It needs a lane that someone owns and writes.
  - The reconciled G1 / G2 rows above say the source owns values and writable DR destinations are not authorised, so ownership of a deformed lane is OPEN.
- **(c) Evaluate at the point of use.** The realization law reads `canonical[i] + Σ_k c_k·D_k[i]` through the template at position i, morph-target style. The surface is never materialized and nothing is written, so this fits the zero-copy template doctrine best.
  - Sparsity gives the cost: only coefficients present (Codec9 presence) and only supports covering i are read.

**Numerics of (b) and (c):**
- The Blendshape output code is affine in the score, so `c_k·D_k` is a linear operand. That use is admissible; a nonlinear code would not be.
- The product goes through widened PmMac, with one rounding at the admitted result, the position code.
- The accumulator width is estimated at about 8 + 9 + ⌈log2 52⌉ = 23 bits (CONJECTURE, not measured; it fits i32).
- **Orientation under deformation is OPEN.** A deformed surface invalidates a carried Signed360 code. The ver-8 precedent, a gradient over the address grid, works only on grid topology. The alternative is to carry orientation bases beside the displacement bases.
- **Not measured:** the support sparsity of any face displacement basis. No basis is in the bundle as read.

### Correction: the reported lack of name-based tensor binding is not a gap

- The myth consumer listed *"no name-based tensor binding"* as gap 3 (FYI on EXO-640).
- Under #2332, names belong to cold model configuration and registration. Execution consumes positional bindings.
- So the missing hot-path name lookup is the intended shape, not a gap. Do not add name-based resolution to the execution path.
- A consumer maps names to positions once, at registration.
- Gaps 1 and 2 (per-call allocation, parity Dequantize per call) stand as reconciled in the DR mapping entry.

## Open

- **Main open question:** whether a fully coded path keeps task-level and visual precision end to end. Every width so far codes one layer or op class while the rest runs in f64; none has been composed on integer arithmetic.
- **Calibration:** the headroom and scale rule, which must become a compile-time `Calibration`.
- **Wide lanes:** how lanes wider than 9 bits are realized.
- **Requant rounding:** the requant multiplier's own Q31 rounding, and Codec8's double rounding at false ties (`codec8.rs:424`).
- **Landmark exit:** an accumulator plus scale, or tile-local codes.
- **EWA:** every table and rounding choice.
- **Deformation:** ownership of a deformed lane (shape b), orientation under deformation, basis support sparsity; shape (c) preferred, unmeasured.
- **Encoder:** the run-time f64 encoder in `lance-graph-onnx::compare9`.
- **Licence:** the face images used for gating.
