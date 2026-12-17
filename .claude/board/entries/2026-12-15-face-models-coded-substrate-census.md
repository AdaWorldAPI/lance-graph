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
- **Class 2 (LUT[a,b]) has no customer** while activations stay linear Codec9: every binary op acts on linear codes, and Logistic is unary. This is an inference from the census. **Scoped (myth hand-back below):** that holds only on the linear-activation branch. On a tanh-domain branch every binary activation op becomes a LUT[a,b] customer. The branch is OPEN, and no width measured so far discriminates between the two.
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
- The accumulator width was first estimated at about 8 + 9 + ⌈log2 52⌉ = 23 bits. **Corrected below:** that is one bit short, and it omits the canonical term and the scale ratios. The bound formula is in the myth hand-back.
- **Orientation under deformation is OPEN.** A deformed surface invalidates a carried Signed360 code. The ver-8 precedent, a gradient over the address grid, works only on grid topology. The alternative is to carry orientation bases beside the displacement bases.
- **Not measured:** the support sparsity of any face displacement basis. No basis is in the bundle as read.

### Correction: the reported lack of name-based tensor binding is not a gap

- The myth consumer listed *"no name-based tensor binding"* as gap 3 (FYI on EXO-640).
- Under #2332, names belong to cold model configuration and registration. Execution consumes positional bindings.
- So the missing hot-path name lookup is the intended shape, not a gap. Do not add name-based resolution to the execution path.
- A consumer maps names to positions once, at registration.
- Gaps 1 and 2 (per-call allocation, parity Dequantize per call) stand as reconciled in the DR mapping entry.

### Myth-session hand-back for EXO-631 (CLAIMED: derivation on paper plus code reading; nothing measured)

The myth session (2026-12-15) sent a refinement of this entry. The orchestrator re-read the cited code and checked the algebra (marked VERIFIED). The rest is CLAIMED.

**1. "No TANH op" does not resolve EXO-630.** These three are distinct:
- linear Codec9 storage, x = s·c, a magnitude plus a polarity plane;
- the tanh-domain calibration, c = Q(255·tanh(x/σ)), carried as data;
- LUT[a,b] laws over two codes of the same calibrated domain.

On the tanh branch, conv accumulation needs a tanh-code → linear-integer LUT8 map. That is no Fisher-z roundtrip, because nothing passes through float.

**2. Coefficients stay in coded space.**
- σ(x) = (1 + tanh(x/2))/2. So t = Q(255·tanh(x/2)) is at once the tanh-domain code of the logit and an affine code of the score: score = (255 + t)/510. Carry u = 255 + t ∈ [0, 510], one exact integer add. VERIFIED algebra.
- **Fold:** ⊘ superseded by the round-3 rest-relative fold below (u_k − u_k^rest, not u_k; at u_k = u_k^rest a coefficient adds nothing). As first stated: A_i = 510·m_p·p_i + Σ_k u_k·m_k·c_k[i]. It is an exact integer, with scales aligned as integer multiples of one unit s_u (s_k = m_k·s_u, s_p = m_p·s_u).
- **Consumption:** position = (s_u/510)·A_i, read as a fixed law. That costs zero roundings, or exactly one, round(A_i/510), taken from the exact A_i. VERIFIED algebra.
- **Width bound:** bits(A) = 1 + ⌈log2(510·m_p·max|p| + 510·Σ_active m_k·max|c_k|)⌉.
  - Illustration: common scale, 9-bit c, 52 active coefficients, |p| ≤ 850 gives 7,196,100, so 24 bits signed. VERIFIED arithmetic.
  - It is a bound, not a result: no basis exists, so support overlap and simultaneous-active counts are unmeasured.
- **Four zeros stay distinct:**

  | zero | code | meaning |
  |---|---|---|
  | observed zero weight | t = −255, u = 0 | contributes exactly 0; skippable |
  | zero signed code | t = 0, u = 255 | contributes ½·D_k; the tanh neutral, not the expression neutral, so never a default for a missing coefficient. ⊘ Neither t = 0 nor t = −255 is canonical rest; rest is the registered t^rest (round 3 below) |
  | polarity | sign of t | says which side of ½ the score is; direction comes only from c_k |
  | NEVER_TOUCHED | !P ∧ M = 0 | excluded, never 0 or ½; carried absent in a presence mask that travels with the result |

  A fifth, structural zero: i ∉ supp(D_k).
- **Drift falsifier for shape (b):**
  - Keep A_i exact and update it only by integer deltas.
  - On a seeded random walk (saturations, sign crossings, NEVER_TOUCHED gaps), the incremental A must equal a from-scratch fold bit for bit every frame.
  - After a return to all t = −255, the output must equal canonical exactly. ⊘ Corrected in round 3: return to the registered t^rest, not to t = −255 or t = 0.
  - Can-fire control: a per-step-rounding variant must drift on the same walk.
  - Shape (c) is stateless; its falsifier is history independence.

**3. Shape (c) already exists in f32 in Myth.**
- `morphing.wgsl:18-46, :94-124` folds only the packed active (index, weight) pairs in the vertex shader (VERIFIED, read).
  - Deltas are resident and target-major: the fetch is (target·vertex_count + vertex)·3.
  - Nothing is written to a deformed store.
  - "Active" means present in the packed list, not changed since the last frame. In the coded analogue that is present and u ≠ u^rest (⊘ corrected from "u ≠ 0": a present coefficient at u = 0 with u^rest = 255 contributes −255·m_k·c_k).
  - The 2,064 B of weights per frame (`mesh.rs:90-114`) was CLAIMED. Lifted in round 3: verified at the source by the myth session (see below).
- **Native analogue (described, not proposed):**
  - The basis is source-owned, target-major SoA lanes with Codec9 planes.
  - It is lent by `borrow_all_present_bound` (`lane.rs:758-769`) and read sparsely through `borrow_all_at` (positions held by the caller under a frame witness, `:862-879`) or `borrow_all_selected_present_bound` (`:884-`). VERIFIED.
  - Evaluation goes into caller-owned execution scratch (reconciled G1: ALU state, never a result).
  - It adds no deformed store, no new owner, no mutable DR API and no memory planner.
- **Gaps:**
  - A law lane cannot carry the fold: a law is "affine over keys, not over signed magnitudes" (VERIFIED `lane.rs:798-807`), so this is an executor fold.
  - `TileLocalFrame` / `I16LocalTile` exist only as plan text.

**4. Lighting is not reconstruction.**
- splat3d EWA has no lighting term: its colour is SH radiance at the view direction (VERIFIED `project.rs:590-602`).
- BodyHelix Gouraud is a pure shade law from the decoded normal.
- **Reconciled with the framing above:** Gouraud triangles and EWA splats remain two coverage realizations of one coded record. The shade law is orthogonal to coverage. EWA coverage × resident appearance × a Signed360 shade law is one coherent composition, with every law over the same record.
- A shade law must name the codec it consumes: `splat3d/helix_orient.rs` is the older codec that BodyHelix refuses to read as Signed360.

**5. Requirements from ranges and gates.**
- **t:** the LSB is 1/510 and half an LSB is 0.00098, about 10× under the 0.01 gate. The upstream 0.033–0.054 error binds.
- **Coefficient error in the deformation:** ≤ Σ max|D_k|/1020; it does not bind.
- **Displacement width w_d:** needs a registered deformation gate (a candidate is one derived from the landmark gate) and a real basis.
- **Must be measured first:** a basis and its support, a registered gate, simultaneous-active statistics, and the tanh-branch widths (the stem is measured below).

### Myth-session hand-back, round 3 (2026-12-16; CLAIMED unless noted; full text on EXO-640)

Read-only on the myth side. No lance-graph contract was touched, and the orchestrator did not re-read the cited myth code this round.

**1. Rest is the registered t^rest (operator-directed correction).**
- Tanh-neutral (t = 0, score ½) is not canonical rest.
- Rest-relative fold: A = 510·m_p·p + Σ_k (u_k − u_k^rest)·m_k·c_k, with u − u^rest ∈ [−510, 510].
- The symmetric magnitude B = 510·m_p·max|p| + 510·Σ_active m_k·max|c_k| keeps the width 1 + ⌈log₂(B+1)⌉. The illustration B = 7,196,100 still gives 24 bits.
- The return-to-rest falsifier returns to t^rest. `_neutral` (index 0) is not a displacement.
- myth's analogue is `Scene::rest_morph_weights` (`scene.rs:626-627`). glTF instantiation does not register it: a consumer gap.
- myth has no integer fold, so the width bound has no in-repo witness.

**2. The 2,064 B figure is verified at the source by the myth session.**
- `MorphUniforms` is `repr(C)` Pod: a 16 B header plus four `UniformArray<Vec4|UVec4, 32>`. Offsets and `size_of == 2,064` are pinned by a test (`uniforms.rs:534-550`).
- Allocated: one 2,064 B buffer per (view × morphed node), holding 128 current and 128 previous pairs.
- Transferred: 0 B when the view does not re-pack (version-gated, `buffer.rs:702-742`). Otherwise exactly 2,064 B, written whole at offset 0 (`buffer.rs:662`), whatever the active count.

**3. Deformation gradient as a common contract (HYPOTHESIS; nothing decided).**
- F = I + Σ w_k G_k is linear in w, as is position. A normal ∝ cof(F)·n and Σ′ = FΣFᵀ are quadratic in w. Orientation through polar(F) is non-polynomial.
- myth's triangle normals are an independent linear ΔN basis, the first-order truncation of cof(F)·n.
- In myth's splats, the covariance sandwich (`gaussian_preprocess.wgsl:1107-1114`) and the native normal through the model inverse-transpose (`:1326-1337`) are where a per-splat F would compose. There is no per-splat slot today.
- Coded consequence: linear terms admit the exact fold. Quadratic terms stay exact at about twice the width. Normalisation and polar need admitted nonlinear operators (class 6, a/√b).
- ndarray splat3d has only a symmetric `Spd3::sandwich` (`spd3.rs:628-663`), so a general F would go through the asymmetric helper (`project.rs:181-188`). Information only.

**Also on EXO-640:**
- myth consumes weights positionally, with no per-frame name resolution.
- It has no per-coefficient presence (NaN reads as inactive); support is dense per vertex; a change is one whole-vector revision.
- Pre-existing myth defect: skinning normals use the bone matrix rather than its inverse-transpose (`skinning.wgsl:63-75`).
- The facecap rig does not match MediaPipe by position, so a cold, total and injective permutation is required.

## Measured: tanh-branch widths on the landmark stem (2026-12-15)

> ⊘ **SUPERSEDED: wrong domain (operator, 2026-12-15).** This probe treated tanh as a runtime float function. It evaluated `tanh` / `atanh` and swept a variable-width code from 9 to 16 bits. That is the mathematical reference, not the executable substrate.
>
> Palette256 / LUT8 / LUT9 Codec9 is mandatory. Its address is fixed at 8 bits, plus the polarity plane for LUT9. Resolution comes from the calibrated table and from LUT composition, never from widening the code.
>
> Wrong as a consequence:
> - the "tanh widths" and "tanh→linear operand B" columns below;
> - the "LUT[a,b] at 12–13 bits = 2^24 entries, impractical" line. A LUT[a,b] is indexed by two palette addresses, so it is always 256×256 = 64 KiB at u8.
>
> The linear-Codec9 column is a valid measurement. The Palette256 census below replaces the rest. The rows are kept as history.

**Setup.**
- **Ops:** the 14 stem convs (ops 2–60) and the four stem PReLU / ADD ops (4, 18, 16, 29), coded one op at a time; the rest of the graph runs in exact f64.
- **Faces, calibration, gate:** as the earlier stem rows. Calibration on images 0–29; 65 held-out faces. Gate: every face mean ≤ 0.5 px and max ≤ 2 px over a 256-px crop.
- **tanh code:**
  - c = round(L·tanh(x/σ)), with σ = r·max|x| over the calibration crops.
  - Decoded through the calibrated table D[c] = σ·atanh(c/L). The saturating code decodes to the top bucket's midpoint, a choice made in the probe.
  - No value is clipped.
- **Arms compared:**
  - linear Codec9 at the same width (H 1.0);
  - the tanh code mapped by a table to a linear integer of B = A+2 or A+3 bits, which is the operand a conv accumulator would read.
- **What is coded:** convs code their activation input. PReLU / ADD code both inputs and the output, since a LUT[a,b] result is itself a tanh code.
- **Held exact:** weights, α and bias. This isolates the activation domain, so these rows are not comparable to the earlier PmMac rows, which also coded weights.
- Scratch probe; nothing implemented.

**Results** (narrowest passing width A, among 9–14 bits; per-σ sweeps r ∈ {1/8, 1/4, 1/2, 1, 2}):

| op | linear | tanh r=¼ | tanh r=½ | best tanh | tanh→linear operand B (r=¼, best of +2/+3) |
|---|---|---|---|---|---|
| conv 2 | 9 | 12 | 9 | 9 | 14 |
| conv 7 | 14 | 12 | 13 | 11 | 15 |
| conv 12 | 10 | 11 | 10 | 10 | 13 |
| conv 15 | 10 | 9 | 9 | 9 | 12 |
| conv 21 | 14 | 12 | 13 | 12 | 15 |
| conv 25 | 12 | 10 | 11 | 10 | 13 |
| conv 28 | 12 | 10 | 10 | 10 | 12 |
| conv 34 | 12 | 10 | 11 | 10 | 13 |
| conv 38 | 12 | 10 | 11 | 10 | 12 |
| conv 41 | 11 | 9 | 10 | 9 | 11 |
| conv 47 | 11 | 10 | 11 | 10 | 12 |
| conv 51 | 9 | 9 | 9 | 9 | 11 |
| conv 54 | 9 | 9 | 9 | 9 | 11 |
| conv 60 | 10 | 9 | 9 | 9 | 11 |
| PReLU 4 | 14 | 12 | 13 | 12 | (no linear operand needed) |
| ADD 16 | 14 | 13 | 13 | 13 | (no linear operand needed) |
| PReLU 18 | none ≤ 14 | 12 | 14 | 12 | (no linear operand needed) |
| ADD 29 | 14 | 12 | 13 | 12 | (no linear operand needed) |

**Reading (MEASURED unless marked):**
- **One fixed σ = ¼·max|x| passes every one of the 18 ops at ≤ 13 bits.** Linear passes 17 at ≤ 14 bits, and PReLU 18 at none up to 14.
  - This linear PReLU 18 row codes the output too. The earlier stem row (inputs only) passed at 14.
  - The hard ops gain 1–2 bits: conv 7 and 21 go 14 → 12, the four PReLU / ADD ops 14+ → 12–13.
  - "Best tanh" picks σ per op on the same 65 faces, so it is optimistic. The fixed-σ column is the fair claim.
- **σ matters.** r = ⅛ fails 9 of 18 ops by 14 bits, and r = 2 fails 6. r = 1 behaves like linear, as the tanh is near-linear over the range.
  - Conv 2 is the exception: at r = ¼ it needs 12 bits against linear 9. Its input is the image, whose values are not concentrated near zero.
- **The storage width shrinks; at the tested operand widths, the conv operand does not.** A conv accumulates linear integers, so the tanh code must go through the table map first.
  - Only B = A+2 and B = A+3 were tested, with the linear grid scaled to the table's largest decoded value. Under those, the hard convs 7 and 21 need a 15-bit operand, against linear's 14.
  - Not tested, and not ruled out:
    - B ≤ A+1;
    - a map whose linear grid is scaled to the calibration range (with saturation) rather than to the table's top entry, which for r = ¼ decodes far beyond max|x|.
  - Whether the tanh branch can narrow the PmMac operand is therefore OPEN. Measured so far, it narrows what is stored and moved.
- **LUT[a,b] size (computed, not measured).** On the tanh branch, the four stem PReLU / ADD ops need 12–13-bit codes. A LUT[a,b] over two 12-bit codes has 2^24 entries (about 32 MiB at u16 per entry), and 2^26 at 13 bits. Today's lut9 stops at 9 bits (2^18). At these widths a binary table is not practical; the realization of those ops on the tanh branch is OPEN.
- **Can-fire / stay-silent:**
  - The identity substitution reproduces f64 exactly.
  - Every op fails the gate at its narrow end on some arm, so the gate discriminates.

## Palette256 census: needle × relational distribution (2026-12-15; analysis from existing contracts, nothing fitted)

**Contracts this reads through (all read in full unless marked):**
- `cognitive-shader-driver/src/palette_perturbation.rs`: the closed law Palette256 × Palette256 → Palette256, 64 KiB. "The hot substrate is already normalized. Runtime code does not reconstruct cosine, Fisher-Z, covariance, or any other continuous representation." `compose4` is three law reads with two register bytes. `hops` folds a path of adjacent pairs with one live byte of state.
- `cognitive-shader-driver/src/immaterial_needle.rs`: the needle is the 8:8 pair address. A 256^4 cross table is refused. A closed P × P → P law is legal.
- `cognitive-shader-driver/tests/moore_palette_pairs_lut.rs`: the law is ordered. Swapping the operands changes the answer.
- `bgz-tensor/tests/palette_pair_argextrema_probe.rs`: arg-extrema over `LUT[anchor,:]` is invariant under a monotone decode. An argmax whose error intervals overlap is refused.
- `bgz-tensor/tests/palette256_reference_contract.rs` and `palette_immutable_salience_probe.rs`: a palette byte is an address, never a relation or a confidence. Reads never retrain the baked reference.
- `lance-graph-tflite/src/lanes.rs`: the certified W3 / W5 lanes. Every unary int8 operator is tabulated over its 256 codes and applied by `lut_u8` / `lut9`, bit-exact against LiteRT per site (`certify.rs`).
- ndarray `simd_stride.rs` (`lut_u8`, `LookupU16`, `lut9`), `U8x64::lookup_u16` (`vpgatherdd`) and `U8x64::permute_bytes` (`vpermb`, `simd_avx512.rs:929-956`).

**The terms:**
- **Palette256** is an immutable, sorted Menge of 256 qualia.
- **a** is a needle: it selects a relational perspective. **b** is the address of a quale in the target domain.
- **LUT[a,b]** is one relation. **LUT[a,:]** is the needle's whole relational distribution: 256 bytes, four 512-bit registers.
- A pair of bytes is a pair of addresses, never a wider scalar. The product of two palettes gives 65,536 distinguishable ordered pairs, not 65,536 levels of precision.

**Reclassification of the 216 landmark-path operators:**

| class | operators | count | realization over existing contracts |
|---|---|---|---|
| order or selection on addresses | MAX_POOL 6, PAD 3 | 9 | MaxPool is arg-extrema over a window, using the sorted order. Measured: order composes on addresses in ≥ 99.99 % of windows, see below. PAD inserts address 0. No table and no new domain. |
| needle row, unary | PRELU 69 | 69 | Each channel's α is a fixed needle. The per-channel distribution `LUT[α_c,:]` is applied to the activation address, with polarity deciding the branch. The rows are immutable and resident, one per channel. |
| relation between two varying addresses | ADD 34 | 34 | A closed law `L(a,b) → c` per (domain_a, domain_b, domain_c). The needle varies per lane, so no single row is hot; this is a 64 KiB law read. |
| fold of weight-needle relations | CONV_2D 70, DEPTHWISE 34 | 104 | The weights are needles fixed at calibration. Each tap reads the weight's row at the activation address, and the taps fold with a closed law, the `hops` shape with one live byte. Fan-in is 9 (depthwise) to 512. No projection is needed if the fold law is closed in a declared domain. Whether a one-byte closed fold keeps fidelity over a fan-in of 512 is OPEN. |

Projection and materialization happen only at a consumer boundary: landmark coordinates for an overlay, coefficients for a consumer that wants numbers, pixels. Landmarks feed Blendshape through MEAN / SUB / SQUARED_DIFFERENCE, which are folds and relations, so no coordinate materialization is required between the two models.

**Activation, affinity and routing as facets of one enclosed domain** (this graph):
- PReLU is an activation facet: a needle row.
- A conv tap is an affinity facet: weight needle × activation quale.
- MaxPool is an order facet: arg-extrema.
- ADD is a composition facet: a closed law.
- No SOFTMAX occurs in any of the three face models. No normalization to a probability distribution is introduced. Blendshape's own MEAN / SQUARED_DIFFERENCE / RSQRT pattern is part of that graph, not added.

**Sharing and immutability:**
- **Weight needles and PReLU α needles** are immutable by construction: the same for every face, observation and version. Their rows are calibrated once and stay resident.
- **Activation addresses** change per observation. Their domain does not.
- **ADD laws** can be shared wherever operators read and write the same domains.
- **Engaging the certified W3 / W5 lanes needs int8 versions of the face models.** Their quantization fixes the immutable domains. The bundle's models are FP16, so the lanes do not yet engage (`unary_int8`, `lanes.rs:93-109`). OPEN, and the operator's decision.

**Resident footprint:**
- A fixed-needle row is 256 B, read in-register as four `permute_bytes` (64 lanes each) plus a two-bit select: existing primitives, not measured.
- Only the rows of needles actually present are hot: the weight codes in use per conv, one row per PReLU channel.
- A varying-needle law (ADD) keeps the whole 64 KiB hot. Its per-element read is a scalar loop in this backend, the failed gate below.
- The peak simultaneous coded working set is about 1 MB (static, above). The hot row count per op needs the int8 domains: OPEN.

**The earlier findings, reclassified:**
- **Linear Codec9 / per-tensor Lloyd / two-address reconstruction-error sweeps** (118 / 123 / 193 of 216 passing). These are oracle fidelity of an approximation only. My per-tensor Lloyd palettes are not Palette256: they were fitted, not immutable. Discarded as domains.
- **"ADD needs a normalization step."** Wrong premise. It came from treating coarse + residue as one scalar refinement. Under a closed law P × P → P no normalization step exists.
- **MaxPool order composition, ≥ 99.99 %.** Stands as an order-facet result. Its palettes were the discarded fits, so it must be re-run on the immutable domains.
- **FACET STRIDE kernels on real address tensors, all with 0 allocations.** These stand:
  - `lut9` 0.55 ns per element;
  - `lut_u8` 0.39;
  - `lookup_u16` decode 0.31;
  - per-channel unary tables 0.45.
- **ADD as a scalar 64 KiB gather.** Failed gate (2.5 ms per 128×128×16 tensor). A missing polyfill (`gather_u16` / `palette_lookup_u8x8` are scalar loops in this ndarray backend), not a representational gap.

## Historical transfer: #1336 / #1337 → Palette256 → #2417 (2026-12-15; read, nothing measured)

**Sources read:**
- the #1336 and #1337 PR bodies and file lists;
- `palette_perturbation.rs` and `quad8.rs` in full;
- `plans/2026-10-06-global-sudoku-replayable-orchestration-v1.md` §2–§4;
- the entries `2026-10-06-affordance-measurement.md`, `2026-10-08-hhtl-nars-moore-value-tenants.md` and `2026-10-06-spofc-do-learn-as-compile-round6.md`;
- `v3/soa_layout/tenants.md` rows 16–20;
- `deepnsm-v2/src/space.rs:158-265` (`Cam96`).

**What each source is:**

| item | status | what it says |
|---|---|---|
| #1336 `palette_perturbation` (merged 2026-10-05, `4f1ac41b`) | SHIPPED contract | `PairAddress = (a<<8)\|b`, one 256×256×u8 law, native Palette256 output, `compose4` with two register bytes, `hops` with one live byte. Never reconstructs cosine or Fisher-Z. No 4D cross table. Not wired into `ShaderDriver::run()`. |
| #1337 `Quad8` (merged 2026-10-05, `ecf29a16`) | SHIPPED contract | Four bytes, two zero-copy readings. The structural reading treats each byte as a set of 3-bit ordinals and enumerates only the occupied points of 8×8×8×8 as `ProductAddress12` (count = product of popcounts; 4,096 dense). The calibrated reading treats `[a:b][c:d]` as two #1336 pair addresses. No LUT and no allocation in the module. |
| "Cartesian" for the 8⁴ product | SUPERSEDED (sudoku plan §2) | "Cartesian" is reserved for the HHTL16 spatial model. Quad8 is a finite bit-lane / ordinal product. |
| 16-byte register reading (16×u8, 8×(8:8), 4×Quad8, Switch16) | SHIPPED as a view, later than #1337 | Register0/1 (D-LXC-29), read only when the slab declares `SlabReading::Register128`. Sudoku plan §4: "a view/schedule over resident state, not a second 16-byte storage owner". The ALU/ISA reading is this later extension. #1337 itself defines only the two readings. |
| `MoorePalettePairs` tenant 19 | SHIPPED layout, semantics CANDIDATE | One `(u8:u8)` pair per Moore slot in the #1336 orientation: "two separate bytes, never one widened u16". |
| CAM-PQ96 = `Cam96 = [u8;12]`, `6×(u8:u8)` | SHIPPED in deepnsm-v2 | Its distance sums 12 independent axis codebooks (`space.rs:253-265`). It reads each pair as two separately composable addresses, not as one 256×256 law address. The codebooks are trained, a different domain class from an immutable palette. |
| "~174 derived distinctions" | UNVERIFIED | No source was found in every `*.md` and README in this repo. The repo's crates were not searched. |
| SPOFC substrate synthesis visualization | NOT FOUND | The README at HEAD carries only `ce64-semantic-upper-half.png`. Commit `50a966c36` is the only README image commit. `docs/architecture/img/` holds two PNGs, neither SPOFC. The SPOFC cycle itself is #1359 (the Round 6 entry): counts fold into `arm_to_truth_u8`, then `GadamerRevision`. |

**The answers:**
1. **Address transformations versus derived readings.**
   - Address transformations, where the output byte is an input byte or a constant: PAD (address 0), reshape, transpose, concat and slice (positions only, FACET STRIDE), and MaxPool (arg-extrema returns an existing address).
   - Derived readings, where the output is a law value: PReLU (needle row), quantize and requantize (unary row), a conv tap (weight-needle row) and ADD (law).
2. **Intermediates kept as pairwise addresses.** Under #1336 a pair exists only as the address of a law read; what crosses an operator boundary is one Palette256 byte (closure). The pair of an ADD or a conv tap is therefore exact, and nothing wider is stored. Where a consumer needs several readings of the same pair, the shipped storage shape is two adjacent bytes (`Quad8`, tenant 19), never a u16 value.
3. **Several relational readings instead of more precision.** HYPOTHESIS, not measured on faces. My 12–14-bit widths measured one scalar code. The alternative keeps the two addresses and reads them through more than one law. The only shipped precedent is Cam96: point to distribution, ρ 0.624 → 0.766, by adding a second axis per rail instead of widening a codebook. That is additive and trained, so it does not transfer as is.
4. **How #1337 relates to the existing contracts.** One set of bytes, with the view chosen by a declaration (`SlabReading`, `ClassView`), never by a copy:
   - the structural view is mask enumeration and a fold, the mask-risc shape;
   - the calibrated view is `PairAddress` into a law;
   - Codec9 / `lut9` is a unary row in sign-magnitude form;
   - a borrowed distribution is `LUT[a,:]` read in-register;
   - the fold is `hops` / `fold_product`, one live byte of state.

   FACET STRIDE is the in-place positional read underneath all of these.
5. **Does p256r collapse two addresses into a scalar?** Yes. My coarse + residue arm decoded `centroid(coarse) + residue` as one value. That is exactly the widening tenant 19 forbids; it was withdrawn above. `PairAddress`'s u16 is an index into the law, ordered but not a magnitude.
6. **Shared immutable domains across detector, landmark and Blendshape.** Shipped precedent: the same bytes take several readings (`Quad8`). For the face models this cannot be answered yet: the 211 / 52 / 109 domains counted above came from float ranges, not from immutable palettes. At the landmark → Blendshape boundary the domains must be equal for sharing; that holds by construction only once int8 domains exist. OPEN.
7. **Where replay is preserved.**
   - A palette is immutable within a version; reads never retrain the reference (`palette256_reference_contract.rs`).
   - Per-observation change is activation addresses: a sparse per-slot `RowDelta` over a borrowed base (thought-git), read by version range through `QueryReference::at(v, rung)` in `temporal.rs`.
   - A changed palette would be a new version identity, never a mutation.
   - I did not find, and did not search for, a shipped type that names a palette version. OPEN.

**Verdict:** the width / tanh / Lloyd census rediscovered an existing capability through the wrong abstraction. It measured how many bits one reconstructed scalar needs. The #1336 / #1337 contracts already carry the needed shapes: a closed law with one byte of state, needle rows, and bytes with several declared readings. No new substrate is called for. What stays open is the int8 domains, the fidelity of a closed fold at fan-in 512, and a SIMD path for varying-needle laws.

## Domain source: TFLite int8 quantization of the face models (DECISION, operator, 2026-12-15; MEASURED, scratch only)

**DECISION:** the immutable Palette256 domains come from TFLite int8 quantization of the face models.

**How the models were made (scratch only; not committed: model files and face images stay out of the repo):**
1. Each FP16 bundle model was widened exactly to FP32. Every FP16 constant and its DEQUANTIZE were folded into one FP32 constant. The fold is exact: max |Δ| = 0.0 against the FP16 model under LiteRT, on Blendshape rows and on landmark crops.
2. Two metadata fixes, with the graph unchanged:
   - the detector and landmark models got a `serving_default` signature;
   - the detector's op-code table carried every code only in `deprecatedBuiltinCode`. Without the fix, the quantizer read every op as ADD and quantized all 37 conv weights as per-tensor asymmetric activations.
3. Quantization used AI Edge Quantizer 0.10.1, recipe `static_wi8_ai8`: weights int8, symmetric, per channel; activations int8, asymmetric, per tensor; min/max calibration.
   - Calibration: images 0–29 (detector, landmark crops) and fixture rows 0–32 (Blendshape).
   - Weight check on every export: per-channel and zero-point 0, except the landmark model's two final convs.

**Gates against the FP32 model, held-out sets:**

| model | held-out | int8 result | gate | verdict |
|---|---|---|---|---|
| detector | 65 faces | 0 lost; weighted-NMS IoU min 0.852; keypoint shift mean 0.92, max 2.35 px (128) | IoU ≥ 0.95 | FAIL |
| landmarks | 65 faces | median of per-face mean 5.80 px; worst mean 37.25 px; worst max 63.0 px (256 crop) | mean ≤ 0.5, max ≤ 2 px | FAIL |
| Blendshape | rows 33–66 | max \|score Δ\| 0.811; mean 0.023 | 0.01 | FAIL |

**What the exports are:**
- **Blendshape:** most of the gap is the input domain. The f32 model fed int8-rounded inputs alone gives 0.758 max. The input is raw landmark pixel coordinates (90–982) on one int8 grid, 1.97 px per step. Keeping the normalization prefix (ops 0–6) in float did not help (0.853), because the graph input itself stays int8.
- **Landmarks:**
  - the quantizer leaves all 69 PReLU ops in float, with a DEQUANTIZE / QUANTIZE pair around each, so the export is not a closed int8 graph;
  - the landmark output's int8 step is 1.02 px, so rounding the output alone uses most of the 0.5 px mean gate.
- **Detector:** a closed int8 graph; the gate miss is the quantization itself.

**Reading:** this measures min/max post-training quantization, nothing else. It does not test the certified lanes, whose claim is bit-exactness against LiteRT running the same int8 model, not fidelity to the float model. The int8 domains these exports fix are measured to cost the gates above.

**OPEN (operator):** which int8 quantization defines the domains. Candidates, none run:
- a different calibration rule (percentile, MSE);
- per-tensor exceptions at the Blendshape input and the landmark output;
- int8 versions from the model's publisher, if any exist;
- `static_wi8_ai16`, which is not int8 activations.

## End to end, fully coded: LUT8 / Palette256 and LUT9 / Codec9 (2026-12-16; MEASURED, scratch only)

> ⊘ **SUPERSEDED (operator, 2026-12-16): a float roundtrip.** This run multiplied every code back to float between ops and measured divergence in float space (pixels, IoU, scores). Decoding back to float is prohibited; divergence is measured on the needle, never as a projection ("LUT[New York, Berlin]", not "roughly 5000 km"). Its LUT9 arm did use the right lane (linear Codec9, ±255, zero point 0, one rounding). The needle measurement to ndarray's contract below replaces it. A tanh-code engine tried in between misread LUT9 as a tanh domain for every tensor; in ndarray, tanh is an odd function and belongs inside a `lut9` table. It was withdrawn unrecorded.

**DECISION (operator, relayed verbatim by the myth session):** "LUT8/9 means fully LUT8/palette256 vs LUT9/Codec9-coded end-to-end measurement. LUT9 needs presence bit, for overflow it needs widening which in some cases is not feasible if the benefit is not perfect." The AI Edge Quantizer int8 model stays an external reference, not the lane.

**Method:** `probes/e2e_coded.py` (scratch) uses the f64 oracle with a coding hook on every op except DEQUANTIZE.
- **LUT8 arm:** activations take an 8-bit affine code, 256 addresses over the calibrated [min, max] with zero exact. Weights are ±127 per output channel.
- **LUT9 arm:** activations take Codec9 sign-magnitude, ±255 with s = max|x| / 255 and zero point 0. Weights are ±255 per output channel.
- **Both arms:**
  - one scale per tensor;
  - PReLU α coded per tensor, as a needle;
  - bias and other constants exact;
  - one rounding per tensor, with exact accumulation between roundings;
  - model outputs read as accumulator plus scale, never coded.
- **Overflow:** values beyond the calibrated range saturate. The saturated fraction is counted per site on the held-out set.
- **Calibration:** images 0–29, or Blendshape rows 0–32.
- **Gates:** against the f64 oracle on the held-out set.
- **Stay-silent check:** the identity hook reproduces f64 exactly (0.0) on all three models.

| model | LUT8 / Palette256 | LUT9 / Codec9 | gate |
|---|---|---|---|
| detector (65 faces) | 0 lost; IoU min 0.810; keypoint shift mean 1.14, max 2.93 px | 0 lost; IoU min 0.889; keypoint shift mean 0.91, max 2.35 px | IoU ≥ 0.95: both FAIL |
| landmarks (65 faces) | median mean 7.95 px; worst mean 62.7; worst max 97.7 | median mean 3.61 px; worst mean 42.4; worst max 64.7 | mean ≤ 0.5, max ≤ 2: both FAIL |
| Blendshape (34 rows) | max \|Δ\| 0.782; median 0.118 | max \|Δ\| 0.764; median 0.083 | 0.01: both FAIL |

**Overflow, and widening it (sites left uncoded, i.e. widened, one model at a time):**

| model | widened sites | effect |
|---|---|---|
| landmarks | 471 and 474: two 1-element side outputs, the presence logistic and one other side output; the dominant saturating sites (61 % / 20 % and 14 % of elements) | landmark errors identical in both arms. These sites are off the landmark path, so widening them has no benefit for landmarks. |
| detector, LUT8 | input image, tensor 0 (4.9 % saturated, because the affine range comes from calibration min/max) | IoU min 0.810 → 0.833; still FAIL. LUT9 does not saturate there. |
| Blendshape | input coordinates, tensor 0 (4.2 %), plus the two normalization statistics 63 and 68 (5.9 % each) | worst case slightly worse (0.93 / 0.94); median better (0.075 / 0.042); still FAIL |

Remaining saturation per site after widening:
- detector: ≤ 0.01 % of elements;
- landmarks: ≤ 0.54 %;
- Blendshape: up to 4.0 %, at sites 64 and 66 downstream of the widened normalization (not widened in turn).

**Reading:**
- LUT9 is better than LUT8 on every model. The polarity plane doubles the magnitude resolution for signed tensors.
- Neither arm holds any gate end to end.
- Single-site overflow does not explain the failures; widening the dominant sites buys nothing that closes a gate. The loss is the composed rounding of one linear code per tensor across the chain (detector 89, landmarks 218, Blendshape 133 coded activation tensors).
- The one-op-at-a-time Codec9 widths (above) passed per op; they do not compose.

**OPEN:**
- Where the composed error accumulates: a per-depth or prefix-coded sweep, not run.
- Whether calibrated Palette256 tables per tensor (immutable, built from the calibration set) change this. Both arms here are linear grids.
- What the operator's widening criterion admits ("not feasible if the benefit is not perfect"). Per these runs, no widened site gives a gate-closing benefit.

## Codec9 needles end to end, to ndarray's contract (2026-12-16; MEASURED, scratch only)

**The contract, read in ndarray (VERIFIED-IN-CODE):**
- **Codec9** (`hpc/codec9.rs`) is a linear lane, c = round(x / s): a u8 magnitude plus one presence/polarity bit.
  - Zero point 0, range ±255, never −256. P=0 ∧ M=0 is the one never-touched sentinel; a touched zero is +0.
  - The exact quotient is rounded once, ties-even or ties-away by type.
  - `encode_touched` saturates at 255. `encode_touched_checked` returns `Wide(i64)` for the exact wide path: the widening.
  - A table is valid only under the scale it was built for.
- **`lut9`** (`simd_stride.rs:170`) is a unary operator over Codec9 lanes, not a domain: a 256-entry table for odd functions; polarity passes through; `table[0] == 0`.
- **DECISION (operator):**
  - 256 is always a needle, exact.
  - 256:256 is always a LUT, a distribution.
  - ~178 noise cells per 256:256 table ((1 − accuracy) × 65,536, accuracy ≈ 99.73 %) is a lab value for a LUT built from Palette256, measured against the needles themselves, in another context. It is **not** a gate for the face models (operator, 2026-12-16).
  - #1336 / #1337 and the Palette256 probes contain no noise count; the figure is the operator's.

**Method (`probes/codec9_e2e.py`):**
- Every activation tensor is a Codec9 needle, s = max|x| / 255 over the calibration set, rounded ties-even.
- Conv and depthwise:
  - weights are Codec9 per output channel;
  - exact integer accumulation with an integer bias;
  - one rounding into the output needle;
  - overflow takes `Wide`.
- MEAN / SUM: exact integer sum, one rounding.
- Relations: one table read T[a, b]. Unary ops: one row read; PReLU: one row per channel.
- MAX_POOL, PAD and positional ops act on needles.
- A table read cannot index a wide needle, so it saturates (counted).
- Measured, never decoded:
  - **isolated accuracy:** each op fed the reference needles of its inputs;
  - **chained identity:** the whole model coded.
- The reference needle is round(x_ref / s) of the f64 oracle tensor.

> ⊘ The "within the 99.73 % budget" column below applies a lab value as a gate. That framing is withdrawn (see the DECISION above). The per-op numbers stand as needle identity against needles derived from the float model.

| model (held-out) | value ops at ≥ 99.73 % isolated identity (lab value, not a gate) | isolated accuracy by op type (median) | chained identity at the outputs |
|---|---|---|---|
| detector (65) | 7 / 72, all RELU | ADD 74 %, conv 75 %, depthwise 90 %, RELU 86 % | 38 % (boxes), 59 % (scores); no face identical |
| landmarks (65) | 0 / 210 | ADD 72 %, conv 75 %, depthwise 67 %, PReLU 93 % | landmarks 12.6 %; presence 0 %; third output 43 % (28 / 65 faces identical) |
| Blendshape (34) | 17 / 117: NEG 8, ADD 7, concat 1, MUL 1 | ADD 75 %, MUL 73 %, conv 86 %, MEAN 85 %, SUB 26 % | 43 %; no row identical |

Positional ops are exact in every model.

**Overflow:**

| model | Wide escapes | saturated at a table read |
|---|---|---|
| detector | 97 lanes / 21 tensors | 121 lanes / 26 tensors |
| landmarks | 2,838 lanes / 59 tensors | 2,362 lanes / 67 tensors |
| Blendshape | 567 lanes / 30 tensors | 1,608 lanes / 49 tensors |

**Reading:**
- **Execution against the needles themselves is exact by construction.** Every table is built from the needles, and every integer sum is exact, so a needle path reproduces its own needle reference.
- **What the per-op numbers measure is domain fidelity:** how far needles taken from the float model's tensors move when an op is computed on needles.
  - Only scale-preserving needle moves stay identical: sign flip, RELU, concat into the same scale, positions.
  - Every op that computes a new value sits around 50–90 % already in isolation, so this is not accumulated execution error.
  - With the float model's needles in, an output differs only through the rounding of its inputs. Each input needle is up to half a step from the value it names, and that crosses an output boundary in a large share of lanes.
  - Ops whose output grid is finer than the information in their inputs show it most: Blendshape's SUB after MEAN (26 %) and its normalization chain.
- **On the face gates, domain fidelity still fails:** the earlier float-gate runs (#2418, and #2420's LUT9 arm) miss every gate.

- **DECISION (operator, 2026-12-16):** "the needles remove most of distribution/LUT, that's by design." Collapsing every tensor to one needle per op discards the distribution that LUT[a, :] / the 256:256 pair carries, so the per-op loss above is the designed loss of a needle-only path, not a defect of the lane.

**OPEN:** how the face path carries the distribution between ops instead of collapsing each tensor to a needle, and where it may collapse (the consumer boundary).

## CE64 register path and Blendshape f / c on ndarray's power sums (2026-12-17; MEASURED, scratch only)

**Settled while designing it (operator, 2026-12-16/17):**
- **Per element, a 256:256 pair.** The pair refers to CausalEdge64, read in full:
  - `isa.rs`: `CausalEdge64` is an ISA register state, nothing travels. `forward` composes S, P and O through one 256×256 table each (`lhs·256 + rhs`), and the truth (f, c) through the instruction's own truth code.
  - "The ISA does not interpret the payload bytes; the caller declares what they mean by the tables it passes"; the reasoning layer above the crate chooses operands, instruction and order.
  - `docs/architecture/ce64-semantic-upper-half.md`: the whole register may be used, orientation and activation included. Bits 46..49 are activation, a signed i4 (+7 excitation … −8 inhibition), never an opcode.
- **f and c belong at the Blendshape boundary:**
  - f = how often the face shows evidence for a coefficient (squint, smirk, frown, …);
  - c = from the spread (standard deviation);
  - both may come from power sums.
- **ndarray's u8 power sums** (`simd_masking_ops.rs`, VERIFIED-IN-CODE):
  - `masked_group_bounded_power_sums_u8` (`:2937`) folds into a 16-byte register `[n, Σx, Σx², reserved]` per group, in 2¹⁶-row tiles proven overflow-free at compile time (`:2840`).
  - `masked_code_counts_u8` + `code_power_sums_u8` (`:5987`, `:6096`) give n, Σx…Σx⁴, min and max exactly from the 256-bin histogram of the codes.
  - `masked_group_bounded_cross_power_sums_u8` (`:3053`) adds Σxy.
- myth #14, asked to be rebased, was already merged (2026-12-17 13:37 UTC, `3bfc9255`); myth has no open PRs.

**The register path (`probes/ce64_tree.py`, a HYPOTHESIS mapping):**
- **O and the activation sign:** O is the value needle (magnitude 0..255); the activation sign is excitation or inhibition (polarity). S and P are identity.
- **Conv taps:** one MUL-law 256:256 read per tap, then a pairwise `synthesis`-style tree of ADD-law reads, each level in its own calibrated scale, then one read that folds in the bias. MEAN / SUM use the same tree.
- **Weights:** one scale per weight tensor.
- **Everything else:** as the needle engine above. f and c are held constant inside the network.

| model | isolated: tree (#2421 exact integer sums) | chained at the outputs: tree (exact sums) |
|---|---|---|
| detector | conv median 27 % (75 %), depthwise 66 % (90 %) | 16 % / 37 % (38 % / 59 %) |
| landmarks | conv median 25 % (75 %) | landmarks 1.3 % (12.6 %); 159,139 lanes saturated at table reads |
| Blendshape | conv median 45 % (86 %), MEAN 60 % (85 %) | 37 % (43 %) |

**Reading (tree):**
- A tree of table reads rounds once per level, so it loses more than exact integer accumulation rounded once.
- In the landmark model, the per-level scales calibrated on the calibration set saturate heavily on held-out faces.
- As a numeric path this tree is worse than #2421's exact sums. The register mapping, not the tree, is what the f / c result below relies on.

**Blendshape f / c (`lut9probe/src/bin/fc.rs`, on ndarray's kernels):**
- **Setup:** 34 held-out rows × 52 coefficients, score needle u = round(255·score).
- **Folds:** each path's needles go through `masked_group_bounded_power_sums_u8` (keyed by coefficient), the 256-bin `code_power_sums_u8` (a column selected by mask, nothing gathered), and `masked_group_bounded_cross_power_sums_u8` (reference × coded).
- **Read at the boundary only:**
  - f = Σu / (255 n);
  - σ_u from n·Σu² − (Σu)², exact;
  - c = 1 − 2σ_u / 255 (my provisional mapping, not ruled);
  - r = Pearson(reference, coded).
- **Can-fire:** the 256-bin path equals the register fold on 104 / 104 coefficient folds.

| coded path | coefficients with \|Δf\| ≤ 0.01 | active coefficients (f_ref > 0.01) with \|Δf\| ≤ 0.01 | active with r ≥ 0.9 | max \|Δf\| | max \|Δc\| |
|---|---|---|---|---|---|
| #2421 exact integer sums | 38 / 52 | 19 / 32 | 17 / 32 | 0.059 (coefficient 1) | 0.365 (coefficient 21) |
| CE64 tree | 33 / 52 | 16 / 32 | 14 / 32 | 0.047 (coefficient 37) | 0.325 (coefficient 21) |

**Reading (f / c):**
- f, the share of evidence, survives better than per-row identity: the mean absorbs much of the per-row noise.
- c is where the coded paths fail. Several near-silent coefficients gain spread that the reference does not have:
  - coefficient 21: σ_u 1.3 becomes 47.8 (rows 65 and 66 carry it; see the HDR section below);
  - coefficients 44 / 45: σ roughly doubles.
- Coefficients 1 and 2 lose spread: coefficient 1, σ 39.50 becomes 10.29; coefficient 2, σ 40.68 becomes 13.90. (Corrected 2026-12-17: this line first gave 39.5 → 10.3 for both.)
- Low r marks the coefficients whose coded spread is noise: 21, 33, 38 and 17.

**OPEN:**
- The evidence threshold and the σ → c mapping (provisional here).
- The register mapping (O value, S/P identity) is a hypothesis.
- Which coded path is admitted: neither, on c.

## HDR exposure and paired power sums for Blendshape (2026-12-17; MEASURED, scratch only)

Spec: EXO-631 "HDR exposure and paired power sums for Blendshape". Probe: `hdrprobe/src/bin/hdr.rs` on ndarray `5f85d089`. It changes no production path and admits no coded model.

**Setup:**
- Fixture: myth `3bfc9255`, `blendshape-v2-oracle`. One base sample, 64 perturbations, then the same closed-eye mesh twice (row 65 coarse, row 66 refined lid).
- x = oracle needle, u = round(255·score) of LiteRT f32. y = candidate needle (#2421 exact sums, or the CE64 tree).
- Strata: rows 33–64, row 65, row 66. The exposure meter is fitted on oracle rows 0–32 and then frozen.
- My f64 reference needles equal the LiteRT needles on all of rows 33–66.
- LiteRT vs NumPy needles differ at two codes: row 47 / coefficient 41 (35 vs 36), as the spec found, and row 3 / coefficient 20 (145 vs 146), a calibration row.

**Reproduction targets: all met exactly.**

| check | result |
|---|---|
| threshold-popcount identity, Σuᵏ = Σₜ((t+1)ᵏ − tᵏ)·H(t), k = 1…4, against `code_power_sums_u8` | 104 / 104 per path; the 256-bin suffix counts equal the `gt_u8_to_mask` popcounts at every cut, 104 / 104 |
| meters (levels 4, 6, 8, 12 quarter-σ; strict shade) | 15 / 52 coefficients with zero integer σ; 44 / 52 with repeated cuts on at least one side (low side 39, high side 22) |
| early exit, 52 coarse/refined oracle pairs | 15 proven passes, 4 proven failures, 33 exact reads, which find 15 more failures |
| negative control (rows 65 / 66 swapped on y) | histograms identical 52 / 52; 38 paired violations across 19 coefficients; equal signed shade hides 11 of those 19 |
| full grid 52 × 256 × 256 | 183 passes, 864,092 failures, 2,543,597 unresolved; zero incorrect early decisions |

The spec's examples hold: coefficient 1 puts both 107 and 33 in bucket [0, 180]; coefficient 9 proves failure from buckets [2, 18] and [174, 255].

**Paired residual y − x** (`masked_group_bounded_cross_power_sums_u8` keyed by coefficient × stratum, then `checked_affine([1, 0, −1, 1], [0, 0]).y()`; code units; 0 missing pairs; scalar cross-check of every group's Σx, Σy, Σxy passed):

| path | stratum | n | bias S/n | MSE Q/n | descriptive var | violations \|x − y\| > 2 | f64 gate failures \|y/255 − s\| > 0.01 |
|---|---|---|---|---|---|---|---|
| #2421 exact sums | 33–64 | 1664 | +1.090 | 36.69 | 35.50 | 581 | 579 |
| | 65 | 52 | +14.58 | 4212.9 | 4000.4 | 32 | 32 |
| | 66 | 52 | +9.58 | 5468.9 | 5377.2 | 33 | 32 |
| CE64 tree | 33–64 | 1664 | +1.701 | 99.06 | 96.16 | 699 | 697 |
| | 65 | 52 | +10.48 | 3719.6 | 3609.8 | 36 | 36 |
| | 66 | 52 | +4.67 | 4949.6 | 4927.8 | 34 | 34 |

The two tests disagree on a few pairs (for example 581 vs 579), so they are reported independently. Per-coefficient rows, including the sample variance for n > 1, are in `fc/hdr.out`.

**Lid contrast (y66 − y65) − (x66 − x65):**
- 19 coefficients have an oracle lid response |x66 − x65| > 2. The response keeps its sign on 10 of them on exact sums and 15 on the tree (a zero response counts as a flip).
- The amplitude does not survive on either path:
  - coefficient 1: −74 becomes −11 (exact sums) and −18 (tree);
  - coefficient 9: +189 becomes 0 and +1;
  - coefficient 10: +146 becomes +24 and 0.
- Rows 65 and 66 dominate the error: their MSE is 115× and 149× that of the perturbation rows on exact sums, and 38× and 50× on the tree.

**Coefficient 21:** the oracle spans 0–6 on rows 33–66. The large coded outliers are the two lid rows: 4 → 203 and 0 → 206 on exact sums, 4 → 201 and 0 → 163 on the tree. The only other violation is row 49, 6 → 9, on exact sums. On rows 33–64 coefficient 21 is nearly exact (MSE 0.47 and 0.56).

**Early exit on the coded paths** (52 × 34 pairs, oracle vs candidate, same frozen meters):
- exact sums: 502 pass, 67 fail, 1,199 unresolved; the exact reads find 579 more failures;
- tree: 495 pass, 86 fail, 1,187 unresolved; the exact reads find 683 more failures;
- zero incorrect early decisions on either path.

**Reading:**
- Everything above is conditional on one base sample: a perturbation response, plus one lid contrast. No coverage claim follows from 34 rows.
- On the perturbation rows exact sums is closer (MSE 36.7 vs 99.1). On the lid rows both paths fail by the same order of magnitude.
- The meter's buckets are coarse where σ is small. 15 coefficients have only two buckets, so most pairs need the exact read.
- CE64 evidence law, kept separate as the spec asks: the proposed σ → c quality curve is dropped, and CE64 confidence stays an evidence weight. This supersedes the provisional c = 1 − 2σ_u/255 above.

**OPEN:** why both coded paths collapse the lid response (on both closed-eye rows they push several near-silent coefficients high, e.g. 21, 17 and 36); whether the meter should be fitted on more than one base sample.

## Weak dependence, Blendshape confidence and the EWA field's range (2026-12-17; MEASURED, scratch only)

Review: EXO-631 "Weak dependence, Blendshape confidence and the range of an EWA field". Pins: lance-graph `b9d0dc82`, ndarray `5f85d089`, myth `3bfc9255` (its `blendshape-v2-bridge/` is byte-identical to `603d3fd`).

**DECISION (review):**
- Keep the long-run standard error as a separate output. NARS revision keeps c = w/(w + k), which stands for independently sourced evidence.
- The factor 2/255 from JC quorum normalizes dispersion across an even number of lenses on one pair. Applied to a time average it has no coverage meaning. Here it is printed only as `c_diag`, a diagnostic; it is never a NARS confidence.
- Four separate questions per coefficient:
  - activity: f = ū/255, with SE_f;
  - mean shift: d̄ = mean(y − x), with an interval;
  - preservation of individual outputs: d², and the share of |d| > 2;
  - field gain: per-frame paired MSE reduction at graph distance h.
- Mean gate (illustrative, fixed window, normal approximation): |d̄| + 1.96·√(V̂_d/n) ≤ 2.55 codes. It assesses mean bias only. Repeated or 52 simultaneous decisions need a joint error budget. The deterministic HDR bucket bounds stay the exact early exit.

**Jirak 2025:** b ≍ n^{1/4}/log n is a sufficient example only for a > 3. The O(n^{-1/2}) rate to the standard normal needs |σ² − σ_b²| = O(n^{-1/2}) (Cor. 2.4). The workspace rule cites Jirak 2016, whose rate n^{1−p/2} holds for 2 < p ≤ 3. JC's current noise check cancels by construction: the prefix contributes zero distance and the shared XOR mask cancels. It needs a bounded refresh process with known covariance, plus a matched independent control.

**Exact lag arithmetic on ndarray folds** (`hdrprobe/src/bin/lag.rs`):
- N_ℓ = n²C_ℓ − nS(A_ℓ + B_ℓ) + mS² from `masked_group_bounded_cross_power_sums_u8`, folded over aligned borrowed slices.
- Residuals use C_dd = C_yy − C_yx − C_xy + C_xx: four aligned folds per lag, no residual buffer.
- 42,642 / 42,642 equal to direct integer centering. It is the same enumeration as the review's `exo631_checks.py` (y over {0, 1, 255}ⁿ, n = 2…7, with and without x).
- The review's script also reproduces here end to end: the controls, the DAV depths, the JC path CVs (h = 10: 0.879991) and the ring table to four decimals.

**Controls (match the review):**
- Alternating 0/2, n = 10,000, b = 1: V̂ = −0.9998, so the result is withheld, not clamped.
- 9/11 against the same scores +20, n = 100, b = 0: both give V = 1 and the same diagnostic index 0.999216. The paired V_d = 0 with a bias of 20 codes (0.07843) is an exact observed discrepancy, and the mean gate fails.

**Bandwidth sensitivity:** refresh process ρ = 0.9 on codes 100/102, n = 10,000; population long-run variance 19, marginal 1.

| b | 0 | 1 | 2 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|---|
| V̂ | 1.00 | 2.79 | 4.40 | 8.23 | 12.24 | 15.49 | 15.72 | 13.62 |

The literal bandwidth gives b = 1 and recovers 2.79 of 19, an SE understated by about 2.6×.

**Fixture readouts:** the 32 perturbation rows, conditional on one base sample, at b = 0 because the row order has no temporal meaning. The lid contrast stays in the section above. Per-coefficient table: `exo631/lag.out`.

| path | mean gate passes | V_d = 0, interval withheld | notes |
|---|---|---|---|
| #2421 exact sums | 20 / 52 | 9 (all exact zero discrepancy) | coef 47 passes on mean (d̄ −0.06) with MSE 42 and 14 / 32 rows off by more than 2 codes |
| CE64 tree | 14 / 52 | 7 | |

The mean gate and output preservation are different questions, as the review says. A mean pass says nothing about individual outputs.

**Masked ring check** (`closed_eyes.json`; 30 eyelid targets; one coarse/refined pair; geometry from the coarse mesh only):

| h | coarse | equal | isotropic | anisotropic | anisotropic beats coarse |
|---|---|---|---|---|---|
| 1 | 21.334 | 3.230 | 2.481 | 2.316 | 30 / 30 |
| 2 | 21.334 | 8.360 | 9.671 | 8.231 | 29 / 30 |
| 3 | 21.334 | 13.522 | 18.167 | 17.465 | 22 / 30 |

Rows 4–7 match the review's table. My independent reproduction, written from the prose description, matches only when the Gaussian weight carries 1/√det S. Without it, isotropic beats anisotropic at h = 1 (2.325 vs 2.523). The edge-length median must be taken per ring. The anisotropic advantage at h = 1 therefore depends on the kernel normalization, and any spec must name it.

**Range (hypothesis only):** in the refresh model the gain is G(h) = ρ^{2h}. If the aperture values 1.45 / 1.55 / 1.65 were Fisher z values, a 10 % gain floor would give 10 / 12 / 15 hops. No mapping between these values and the DAV aperture has been established. The DAV floor 0.0025 at a = 0.62 gives depth 12, a chosen probe setting. JC's sampled CVs (0.86–0.90 at h = 5…13) lie above the 0.45–0.65 band and inside the looser 1.75× path-dispersion criterion.

**Myth #14 twin run, as a lag profile** (2026-12-17; MEASURED, scratch only; sensitivity, not physical dependence):
- **Setup:**
  - myth `3bfc9255`, `detect_for_video`, oracle lane, through a scratch test (`twin_lag.rs`) in an extracted copy, never committed to myth.
  - Two landmarkers per clip; the twin sees frame 0 one level brighter.
  - Clips: `reference.py`'s own `clip_frame`, copied verbatim; 41 frames, with frames 30–32 blank.
  - Source images: Face Synthetics 30–37, not WIDER, with the f64 detector box standing in for the annotation. No MediaPipe. Images stay in the scratchpad.
- **The lag profile across 8 clips, with frame index = lag:**
  - motion frames 1–29: mean landmark distance 0.04–0.13 px, with no trend in lag;
  - 54–113 of the 8 × 52 blendshape needles differ per frame;
  - max needle difference up to 46 codes at lag 2.
  - Per clip, the mean at frame 29 against frame 0: clip 00 decays (0.25 → 0.014 px); clip 05 grows (0.19 → 0.44 px, peak 0.59).
  - Without a reset, no clip returns to identity inside 29 frames.
- **Control flow can diverge.** In clip 06 the original loses the face at frame 18, the twin at frame 17. The two re-detect one frame apart. At frame 20 they differ by 2.88 px mean and 10.3 px max, and by 78 codes on one blendshape. That is 20 frames after a one-level input change.
- **Reset is exact.** On both sides a detector run restores bit-identity: clip 03 from frame 2, clip 06 from frame 22, and every clip on frames 33–40.
- **Reading:**
  - The tracking ROI carries frame 0's perturbation until the next detector run. Within a segment the effect does not decay over 29 frames, so no summable dependence can be read off this.
  - Segments for any variance estimate must split at detector runs, as the review asks.
  - Clips 03 and 06 re-detect mid-motion, so on these synthetic faces G4's fixed detector-schedule assertion would not hold. This is a fixture difference, not a claim about myth.
- Artifacts: `twin/twin_lag.tsv`, `twin/lag_profile.out`, `twin/scripts/clips.py`.

**Synergies with myth #15** ("G4 admission: licensed fixtures", head `fe64fc22d`, open; read in full):
- **Licence:** #15 rejects Microsoft Face Synthetics as non-commercial (Research Use of Data Agreement). Every face image used by this entry's detector and landmark probes and by the twin run is from that sample. Under #15's ruling they serve only as lab evidence, and admission evidence moves to SFHQ-T2I SDXL (dataset MIT; SDXL output unclaimed). This answers the Licence open point below, pending the SDXL `tiny-sample.zip`, which is not in this container.
- **Schedule rule:** #15 replaces G4's fixed detector schedule with the G3 rule (the detector runs exactly when the previous frame left no face).
  - On the twin clips here: 0 breaks on either side over 328 frames. The old fixed schedule fails 2 of 8 clips.
  - The rule's reset points are the segment boundaries the weak-dependence estimator needs.
- **Gap in the twin sensitivity:** both versions of `admission.rs` measure the twin only where Myth, MediaPipe and the twin all have a face. A presence disagreement between Myth and its twin therefore never registers. Here clip 06, frames 17–19, has three such frames.
- **Max bound:** the max bound (≤ 2 × twin max) inherits single control-flow events. Here one schedule shift gave 10.3 px, against 0.4–3.9 px elsewhere. The p95 bound is the informative one.
- **Coded lanes:** #15's sensitivity-relative bound is the natural yardstick for a coded `ExecutionPolicy` (#2421, #2424). It needs a needle-domain analogue for blendshapes, where #15 keeps an absolute 0.5. The paired-needle folds above can provide it.
- The two halves were posted on myth #15 (2026-12-17): the twin-run findings, then what #2424 brings to #15.

**Plan for the coded lanes: what #15 brings to EXO-631** (#15 was written without reading this entry):
1. **Fixtures:** rerun every face probe in this entry (detector, landmarks, Blendshape, twin) on SFHQ-T2I SDXL through `fixtures.py`. Face Synthetics results stay lab evidence only.
2. **Many base samples:** the Blendshape evidence here is conditional on one base sample. #15's references give 68 IMAGE faces and 328 VIDEO frames with MediaPipe blendshapes. Fold their needles through the same paired cross power sums, which gives the multi-sample population the weak-dependence review requires before any coverage claim.
3. **Time series:** the VIDEO clips, split at #15's G3 reset points, are the segments for the long-run variance (exact lag folds above). Report n, b and V̂ per segment, and withhold V̂ ≤ 0.
4. **Noise yardstick:** judge coded divergence in needles against the oracle twin's needle divergence (54–113 of 416 needles per frame on the synthetic clips), never against zero.
5. **Admission shape:** a coded lane runs through #15's harness as a new `ExecutionPolicy`. It is admitted only if its tracked p95 and max stay within #15's twin-relative bounds, and its blendshape needle residual passes the relative bound described above, alongside the closed-eye lid contrast.
6. **Precision bar:** #15's SDXL IMAGE landmark max is 0.0756 px against MediaPipe. Today's coded landmark paths (1.3–12.6 % needle identity) are far from it. The landmark lane is the furthest from admission.

**Collab probes P1–P3, lance-graph side** (2026-12-17; MEASURED, scratch only; Face Synthetics, so lab evidence only; the split was sent to the myth session as M1–M4):
- **Data contract:**
  - `rows.tsv` with segment ids per side (incremented at every detector run) and presence per source;
  - `needles_<src>.u8`, [row][52], u = round_ties_even(255·clamp(score, 0, 1));
  - Myth's exact Blendshape inputs (`gather_pixels` on the smoothed landmarks).
  - Dumped by a scratch test in the myth copy and folded by one probe, `hdrprobe/src/bin/collab.rs`, on ndarray `5f85d089`.
- **P1, the twin needle yardstick (Myth vs one-level twin, 296 jointly present rows):**
  - n 15,392 needles; bias −0.008; MSE 3.99 codes²; 416 needles off by more than 2 (2.7 %); 2,290 differ at all, equal to the first twin run's count.
  - The largest per-coefficient MSE is 22.0 (coefficient 14).
- **P2, per segment:**
  - 3 presence disagreements, exactly clip 06 frames 17–19 (can-fire), and none elsewhere.
  - Every return segment is all zero, with V̂ withheld (stay-silent).
  - In the motion segments, V̂ of the per-frame differing-needle count roughly doubles from b = 0 to b = 2 (for example 39 → 90 and 10 → 22). The divergence is positively autocorrelated, so the effective n is below the frame count.
- **P3, the #2421 exact-sums lane on Myth's video inputs** (calibration frozen on fixture rows 0–32, 298 present rows):
  - **Sanity:** the f64 reference needles equal Myth's oracle needles on all but 2 of 15,496.
  - **Calibration transfer:** isolated accuracy 8 / 117 value ops (17 / 117 on the fixture); the input-centering SUB is at 28 %; 12,088 saturated table reads.
  - **Output:** chained identity 43.6 %; one output needle escaped wide (258), so that row is excluded and counted.
  - **Against Myth's oracle:** bias +0.95, MSE 116.5, 5,373 of 15,444 needles off by more than 2 (34.8 %).
  - **Against the twin yardstick:** 13× the rate of needles off by more than 2 and 29× the MSE. The coded lane also differs on return segments, where the twin is exactly zero.
  - **Stay-silent control:** Myth against itself gives 0 everywhere.
  - **Verdict:** the exact-sums Blendshape lane fails a twin-relative bound by more than an order of magnitude. Calibration does not transfer from the one-sample fixture to the video coordinate range.
- Artifacts: `twin/dump/`, `twin/p12.out`, `twin/p3_fold.out`, `twin/p3_control.out`, `twin/p3.log`, `twin/scripts/codec9_video.py`.

**Myth side, as reported by the myth session** (myth #15 commit `42f8213`; their measurements, not re-run here):
- **M1:** `oracle_lane.rs::blendshape_stage_keeps_the_closed_eye_lid_contrast` runs in CI and accepts any Blendshape stage.
  - It asserts the lid deltas from this entry (coefficients 1 −74, 2 −62, 9 +189, 10 +146, 44 +18, 45 +25), reproduced exactly from LiteRT needles.
  - The oracle lane passes 19 / 19 responsive coefficients; scores × 0.1 fail 19 / 19.
- **M2:** `admission.rs` VIDEO.
  - Every detector frame is held to < 0.05 px against MediaPipe.
  - Tracked frames are bounded relative to the twin's opening-motion sensitivity, counting only frames where Myth and the twin share detector history.
  - Presence splits and diverged frames are reported, not asserted: 0 and 0 on WIDER and SDXL. The clip 06 divergence here was specific to Face Synthetics.
  - Ratios to the sensitivity (p95, max): WIDER 0.66, 1.03; SDXL 0.63, 1.22.
  - Per segment on SDXL, Myth-vs-MediaPipe p95 is at or below the twin's p95 in every opening-motion segment.
- **M3:** this entry's `collab.rs`, run by the myth session on SFHQ-T2I SDXL with MediaPipe 1.4.0 references (myth #15 `aeb7fe7` for the dump contract; only aggregates were returned; ndarray `5f85d089`, rustc 1.100.1). Stay-silent control (Myth vs Myth): 0 everywhere.

  VIDEO, 8 clips × 41 frames, 302 jointly present rows (15,704 needles), 0 presence disagreements:

  | pair | bias | MSE | \|d\| > 2 | differ |
  |---|---|---|---|---|
  | Myth vs MediaPipe | +0.024 | 4.168 | 549 (3.50 %) | 2,686 (17.1 %) |
  | Myth vs twin | +0.044 | 5.509 | 767 (4.88 %) | 2,936 (18.7 %) |

  - **The needle-domain blendshape bound:** MediaPipe ÷ twin gives MSE 0.757, |d| > 2 0.716 and differ 0.915. Myth's gap to MediaPipe is inside its own one-level sensitivity, consistent with #15's landmark ratios on the same clips (p95 0.63, max 1.22).
  - **No outlier coefficient:** the largest per-coefficient MSEs against MediaPipe (coefficients 20, 1, 18, 40, 14; 17–30) match the twin's on the same coefficients (16–32).
  - **Per segment:** clip 00's opening carries most of it (376 vs MediaPipe, 443 vs twin). Return segments are 0 against the twin (exact reset) but small and nonzero against MediaPipe (21, 4, 0, 0, 0, 0, 13, 0).
  - **Autocorrelation:** V̂ rises from b = 0 to b = 2 in most motion segments (clip 00 vs MediaPipe 52.8 → 176.7), as P2 found here.

  IMAGE, 68 independent faces (3,536 needles):
  - Myth vs MediaPipe: bias +0.0003, MSE 0.0054, 0 needles off by more than 2, 19 differ by one code (0.54 %).
  - Landmark divergence max 0.0756 px.
  - No coefficient's mean moves by more than 0.03 codes across independent faces: the first population result (P5).

  Against P3: on the same metric, an independent float implementation (MediaPipe) is 3.5 % (VIDEO) and 0 % (IMAGE) from Myth, and the twin is 4.9 %. The exact-sums coded lane is 34.8 %, about 10× further. M4 stays parked.

**Twin probe and P1–P3 rerun on SFHQ-T2I SDXL (licensed fixtures)** (2026-12-17; MEASURED, scratch only; no face data committed):
- **Fixtures:** `tiny-sample.zip` from the HF mirror `bitmind/SyntheticFacesHighQuality-T2I` (48,592,609 bytes, sha256 `d0f25d45…a1488`), through myth #15's `fixtures.py` (rev `aeb7fe7`, read in full): 69 SDXL images.
- **Clips:** #15's `reference.py` `clip_frame` and selection rule (landmark bounding box of the photo; frame 0 must show a face; first 8 in manifest order). MediaPipe can't run here (no libEGL), so Myth's IMAGE-mode landmarks frame the clips. The clips therefore differ in pixels from the myth session's MediaPipe-framed SDXL clips.
- **Cross-check against #15:** Myth finds a face on 68 / 69 photos, the same count #15 reports for MediaPipe.
- **Twin lag profile** (8 clips × 41 frames):
  - Divergence on motion frames 1–29: 0.05–0.18 px mean, no trend in lag. 61–151 of 416 needles differ per frame, up to 158 codes on one coefficient at frame 27.
  - 0 presence splits and 0 diverged detector frames, so the clip 06 control-flow event on Face Synthetics does not recur here, matching the myth session's SDXL result.
  - Clip 00 loses the face at return frames 33–34 on both sides, with re-detection exactly there.
  - Every return frame is bit-identical.
- **P1/P2, Myth vs twin** (302 jointly present rows, 34 joint segments; stay-silent control 0 everywhere):
  - bias +0.009, MSE 7.55; 739 of 15,704 needles off by more than 2 (4.71 %); 2,932 differ at all.
  - The myth session's MediaPipe-framed SDXL clips gave 4.88 % and 2,936: close agreement across independent framings.
  - The higher MSE comes from one coefficient: coefficient 12 at MSE 84.7, with a single 158-code event.
  - V̂ again rises with b in most motion segments (for example clip 04, 55 → 151).
- **P3, the #2421 exact-sums lane** (calibration frozen on the fixture):
  - isolated 14 / 117 ops within budget; input-centering SUB 28 %; 7,897 saturated reads; no wide output needles;
  - against Myth's oracle: bias +1.09, MSE 158.8, 5,636 of 15,704 needles off by more than 2 (35.9 %);
  - that is 7.6× the twin's rate and 21× its MSE, and about 10× MediaPipe's 3.5 %;
  - sanity: the f64 reference needles equal Myth's oracle needles on all but 4.
- **Verdict:** on licensed faces the picture holds. Myth's own one-level sensitivity and an independent float implementation sit at 3.5–4.9 %, and the coded lane at 36 %. M4 stays parked.
- Artifacts (scratch): `sdxl/lag_profile.out`, `sdxl/p12.out`, `sdxl/control.out`, `sdxl/p3_fold.out`, `sdxl/p3.log`, `sdxl/scripts/`.

**The coded Blendshape lane recalibrated on SDXL frames** (2026-12-17; MEASURED, scratch only):
- **Split:** per-tensor scales fitted on Myth's Blendshape inputs from SDXL clips 00–03 (150 present rows); measured on the held-out clips 04–07 (152 present rows). The engine (`codec9_e2e.py`) is unchanged; only the calibration rows differ. Every source is scored on exactly the same held-out rows (`collab.rs`).
- **Held-out result, against Myth's oracle:**

  | source | rows | MSE | \|d\| > 2 | bias |
  |---|---|---|---|---|
  | twin (one-level sensitivity) | 152 | 1.51 | 244 / 7,904 (3.1 %) | +0.02 |
  | lane, fixture calibration | 152 | 163.3 | 2,991 / 7,904 (37.8 %) | +1.39 |
  | lane, SDXL calibration | 142 | 154.4 | 2,649 / 7,384 (35.9 %) | +3.79 |

- **What changed:**
  - saturated table reads fell from 26 to 11 per row;
  - chained output identity stayed at 42.9 % (43.7 % before);
  - the input-centering SUB fell further in isolation (19.7 %, from 28 %);
  - 10 held-out rows (clips 04 and 07) produced wide output needles and are excluded, counted. The clips 00–03 maxima do not cover clips 04–07.
- **Reading:** recalibration moves the rate by about 2 points and roughly triples the upward bias. Calibration is not the lever. With saturation mostly gone, the residual error comes from rounding every op once into a u8 needle, which is the designed loss of a needle-only path (DECISION, 2026-12-16, above). The lane is still about 12× the twin's rate on the same rows. M4 stays parked.
- Artifacts (scratch): `sdxl/recal.log`, `sdxl/hold_{twin,coded,recal}.out`, `sdxl/scripts/codec9_recal.py`, `sdxl/dump_hold/`.

**Residue between ops: wide accumulator and 256:256 on the coded Blendshape lane** (2026-12-17; MEASURED, scratch only):
- **CORRECTION (2026-12-17, later the same day): the "256:256" arm below is NOT the #1336 reading, and the wide accumulator is a width measurement.**
  - #1336 (`palette_perturbation`, SHIPPED): `PairAddress = (a<<8)|b` is the address of a read into one 256×256×u8 law, whose output is one Palette256 byte. Tenant 19 (SHIPPED layout): "two separate bytes, never one widened u16". This entry's #1336 / #1337 section, answer 5: decoding `centroid(coarse) + residue` as one value "is exactly the widening tenant 19 forbids; it was withdrawn".
  - The arm below decoded each pair as `K[a] + n/255 · width`: one reconstructed 16-bit scalar per value, the withdrawn reading under a new name. Its two rows (5.0 % uniform, 10.1 % quantile) measure a widened scalar, not 256:256 as #1336 defines it. They are relabelled in the table; the numbers stay as measured.
  - Carrying R residue bits between ops is a wider scalar too: the "how many bits does one reconstructed scalar need" census that the verdict of the #1336 / #1337 section calls the wrong abstraction. What stands as a measurement: one needle per op loses most of the accuracy, and a wider scalar recovers it. What it does not show: whether the #1336 route (keep the two bytes as addresses; a law read produces the next byte) recovers it. That is unmeasured.
- **Correction first: a scale bug in the lane's dump mode** (VERIFIED-IN-CODE, `probes/codec9_e2e.py:223-224`). With `DUMP` set, the 1/255 score scale is set on the output and its direct positional source only. The LOGISTIC that computes the score (op 179) keeps its calibrated scale (max ≈ 0.86), and the RESHAPE / STRIDED_SLICE after it relabel those needles at 1/255. Found by a float-mode run of the emulation: every value op matched the oracle except those two positional ops, off by 16 %.
  - Every coded-lane figure taken in dump mode carries it, but its size is the gap between the LOGISTIC's calibrated max and 1.0, so it depends on the calibration set (MEASURED, `sdxl/scripts/logistic_max.py`): fixture rows 0–32 (P3) give max 0.9742, a 2.6 % inflation; SDXL clips 00–03 (recalibration) give 0.8588, a 14.1 % inflation.
  - Re-run with the original code on the recalibration split: 35.7 % off by more than 2, MSE 157 (reproduces the table). With the scale set along the whole chain back to op 179: **33.0 %, MSE 82, bias +0.55**.
  - **P3 re-taken with the fix** (`codec9_e2e.py` now sets 1/255 on the whole chain; its log reads "positional ops exact: True", False before), scored against Myth with `collab.rs`:

    | corpus | rows | MSE before → after | \|d\| > 2 before → after | bias before → after |
    |---|---|---|---|---|
    | SDXL | 302 | 158.8 → 150.5 | 35.9 % → 35.9 % | +1.09 → +0.58 |
    | Face Synthetics | 297 → 298 | 116.5 → 110.0 | 34.8 % → 34.6 % | +0.95 → +0.40 |

    One Face Synthetics row that had a wide output needle is now in range, so its presence split is gone.
  - The P3 figures stand to within the rows above; the recalibration table overstated the gap to the twin. "Calibration is not the lever" stands.
- **Method** (`sdxl/scripts/wide_acc.py`): same graph, same calibration (clips 00–03), same 152 held-out rows (clips 04–07), scored against the f64 oracle's needle u = round(255 · score). Each tensor travels as an integer at its needle scale / 2^R (R residue bits), no saturation. Linear ops (conv, mean, add, mul, div, PReLU, concat) are one rounding of the exact value. LOGISTIC / SQRT / RSQRT either read the LUT9 row at the needle plus linear interpolation by the residue (`interp`, integer only), or a full-width table (`full`). One rounding into the output needle at the end.
- **Controls:**
  - stay-silent: float weights, R = 16, `full`: **0.00 % differ** (all 133 ops match the oracle in float mode);
  - equivalence: R = 0 with saturating reads vs the needle lane: aggregate 33.15 % vs 33.02 %, but 11.8 % of needles differ (mostly ±1). Probable cause: the interpolation clamps code +255 to the +254 row. Not resolved.
- **Results** (held-out, 9-bit per-channel weights unless noted; twin on the same rows 3.1 %, MSE 1.51):

  | lane | differ | \|d\| > 2 | MSE |
  |---|---|---|---|
  | needle after every op (scale fixed) | 55.1 % | 33.0 % | 82 |
  | wide R = 2, interp | 41.7 % | 14.0 % | 5.9 |
  | wide R = 4, interp | 32.7 % | 5.7 % | 1.37 |
  | wide R = 8, interp | 30.8 % | 4.6 % | 1.05 |
  | wide R = 16, interp | 31.0 % | 4.6 % | 1.05 |
  | wide R = 8, full table | 30.5 % | 4.3 % | 1.02 |
  | widened scalar `K[a] + n/255 · width` (labelled "256:256"; NOT the #1336 pair), uniform knots | 31.9 % | 5.0 % | 1.25 |
  | the same widened scalar, quantile knots | 34.6 % | 10.1 % | 6.1 |
  | wide R = 4, 12-bit weights | 20.9 % | 1.2 % | 0.42 |
  | wide R = 16, 12-bit weights | 8.3 % | 0.00 % | 0.087 |
  | wide R = 16, 16-bit weights | 4.6 % | 0.00 % | 0.046 |

- **The "256:256" arm** (`sdxl/scripts/wide_arch.py`; see the correction above: a widened scalar, not the #1336 pair): each value is stored as two bytes, a cell of 257 knots and a position inside the cell, but decoded into one value `K[a] + n/255 · width` before every op; nonlinear ops read F at the knots plus the position times the cell's slope. Uniform knots over ±1.25 max|x| of calibration: 25 values outside the knots. Quantile knots: 3,370 outside, and the sparse tail cells are too wide to interpolate a LOGISTIC across.
- **Reading:**
  - As a width measurement: one needle per op is the main loss; a scalar about 4 bits wider takes the lane from 33 % to 5.7 %; past R = 8 nothing changes.
  - LUT9 stays usable with the residue: interpolating the row by the residue is within 0.3 points of a full-width table.
  - The widened 16-bit scalar with uniform knots behaves like the wide accumulator; with quantile knots it is worse. Neither says anything about the #1336 pair reading.
  - With residue in place, the 9-bit weights set the floor (4.6 %); 12-bit weights reach 0.00 %, and R = 4 with 12-bit weights (1.2 %) is below the twin.
- Artifacts (scratch): `sdxl/wide_{fixed,orig}.out`, `sdxl/arch_{uniform,quantile}.out`, `sdxl/scripts/wide_{acc,arch,debug}.py`, `sdxl/scripts/logistic_max.py`, `{sdxl,twin}/p3_fold_fixed.out`, `{sdxl,twin}/p3_fixed.log`; the pre-fix dumps are kept as `*_scalebug`.
- Frame sizes: every Face Synthetics and SDXL clip frame is 480 × 360, so myth #16's resampler tie fix (fractional shrink factors) does not touch P1–P3 here.

**OPEN:**
- The #1336 route on the Blendshape lane: which law each op reads its pair through, checked against `palette_perturbation.rs` before any code; then whether keeping pairs as addresses recovers what the per-op needle loses.
- Composition of the residue with the 9-bit weight floor (a width measurement, labelled as such): which weight width and residue width meet the twin at least cost.
- The R = 0 equivalence control (11.8 % of needles differ).
- Frozen-graph gain-curve test with simultaneous lower bounds through h = 13, on graphs large enough to reach it.
- Twin run on the WIDER clips with MediaPipe references; longer stable segments.
- Segmenting at gaps and resets; a coverage study on multi-clip stable segments.
- Jirak–Wahl ellipse stability needs an independent perturbation bound x; the moments alone do not supply it.

## Open

- **Domain:** Palette256 / LUT8 / LUT9 Codec9 is mandatory (operator, 2026-12-15). Still open:
  - the source of the immutable domains for the FP16 face models (int8 versions);
  - whether one-byte closed folds keep fidelity at conv fan-in;
  - hot-row counts;
  - a SIMD read path for varying-needle laws.
  
  The earlier "tanh branch" framing is superseded.
- **Gate and basis:** a registered deformation gate and the source of a displacement basis; presence-mask transport with the fold result.
- **Main open question:** whether a fully coded path keeps task-level and visual precision end to end. Every width so far codes one layer or op class while the rest runs in f64; none has been composed on integer arithmetic.
- **Calibration:** the headroom and scale rule, which must become a compile-time `Calibration`.
- **Wide lanes:** how lanes wider than 9 bits are realized.
- **Requant rounding:** the requant multiplier's own Q31 rounding, and Codec8's double rounding at false ties (`codec8.rs:424`).
- **Landmark exit:** an accumulator plus scale, or tile-local codes.
- **EWA:** every table and rounding choice.
- **Deformation:** ownership of a deformed lane (shape b), orientation under deformation, basis support sparsity; shape (c) preferred, unmeasured.
- **Encoder:** the run-time f64 encoder in `lance-graph-onnx::compare9`.
- **Licence:** the face images used for gating.
