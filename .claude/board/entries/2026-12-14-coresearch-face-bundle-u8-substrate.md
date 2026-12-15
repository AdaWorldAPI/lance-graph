# Coresearch: MediaPipe face bundle on the u8 / Codec9 substrate — purpose census and exploration map (EXO-628, EXO-631)

**Date:** 2026-12-14 · **Status:** OPEN — exploration map; ratifies nothing, nothing built · **D-id:** D-MYTH-FACE-0 · **Crate:** `crates/lance-graph-tflite` (lab) · **Council:** premise gate (twice: on the question, then on the map), 5 scouts (code cartographer, internal prior art, literature, systems, concepts), crosswalk, 3 co-architects (bridge, firewall and fit, falsifier). All on Opus. Direction: Linear EXO-630 (DECISION, operator). Brief: EXO-631.

## Question

For the three models of the MediaPipe Face Landmarker bundle (face_detector, face_landmarks_detector, face_blendshapes V2): how is each op's PURPOSE realised in u8 / Codec9 (DR512 P×M) without float, and where must a value genuinely leave the substrate, and why?

**Premise gate: PREMISE-SPLIT.** The question was asked as five separate questions:

- **Q1, weight width.** One byte, or limbs?
- **Q2, activations between ops.** Linear Codec9 with one requant per layer.
- **Q3, the comparison lane.**
- **Q4, the precision gate.** Task metrics on real faces.
- **Q5, a factual correction:**
  - TFLite int8 is affine and uniform. tanh appears only in its TANH/LOGISTIC table kernels.
  - TFLite has no Fisher-z step.
  - This bundle has no int8 path: it is FP16 weights with f32 activations.

The direction's "never lose mantissa bits" means one thing for weights, an offline frame, and another for activations, where each requant rounds once.

## Re-verified facts (MEASURED here; scripts in the session scratchpad, not committed)

- **The bundle.** `face_landmarker/float16/1/face_landmarker.task`, from the public MediaPipe model store. Its three `.tflite` files match the SHA-256 pins in `tools/face_models_oracle.py:27-31` (PR #2382).
- **Op census:**

  | model | ops | breakdown |
  |---|---|---|
  | detector | 164 | DEQUANTIZE 74, CONV 21, RELU 17, DEPTHWISE 16, ADD 16, PAD 11, RESHAPE 4, MAX_POOL 3, CONCAT 2 |
  | landmarks | 471 | DEQUANTIZE 251, CONV 72, PRELU 69, DEPTHWISE 34, ADD 34, MAX_POOL 6, PAD 3, LOGISTIC 1, RESHAPE 1 |
  | blendshape | 182 | 8 LayerNorms (MEAN 18, SQUARED_DIFFERENCE 8, RSQRT 8, …), CONV 19 (1×1), LOGISTIC 1 |

- **Exact integer weight width.** On a per-output-channel integer grid holding every FP16 weight exactly, the signed bits needed are, as p50 / p99 / max:

  | model | p50 | p99 | max |
  |---|---|---|---|
  | detector | 20 | 25.75 | 28 |
  | landmarks | 20 | 28 | 29 |
  | blendshape | 19 | 23 | 25 |

  Only 2–4 % of channels fit in 16 bits. Lossless therefore means ~3 u8 limbs plus a per-channel exponent. One Codec9 byte drops bits by construction.
- **PReLU slopes.** 4672 channels: 18.2 % negative α, 73.5 % in [0, 1), 9.4 % with |α| > 1, max 19.8. It is a general two-slope gate, not a ReLU, and it is non-monotone where α < 0. This independently reproduces the old session's census.
- **The earlier "idealised Codec9" errors are not decision-grade** (detector max 17.2, landmarks 49.2, from D-TFLP-IMPROVED-1). The sim's inputs were seeded uniform noise and its activation scale was max-abs on that noise (`face_models_oracle.py:218-243, 329-335`). The error is raw tensor max-abs, not a task metric.
- **"LUT9 ~99 % vs LUT8 ~84 %": no source found.** The search covered lance-graph, ndarray and thinking-engine `.claude` docs and code, using a stated regex space. Entry `2026-12-04-tflite-easyocr-ce64-certified-lanes.md:62` already records the same failure to find it. The PR F hand-back on EXO-631 reports that it did not reproduce. **OPEN.** Do not cite it.

## Purpose census (per op)

| op | purpose | realisation without float | roundings |
|---|---|---|---|
| input affine | detector `(p−127.5)/127.5`, landmarks `p/255`: affine of a **u8 pixel**, confirmed by the decoded `TFLITE_METADATA` NormalizationOptions (P16, two runs) | fold into conv #1's weights and bias offline. Detector: the code is `c = 2p−255` at scale 1/255, so normalised 0 is the +0 code and SAME padding writes +0 lanes (row 10); padding with pixel 0 instead is wrong at the borders. Landmarks: mean 0, the pixel byte is the code | 0 |
| DEQUANTIZE (74/251/49) | FP16 constant unpack: storage, not compute | offline cold bake to weight codes (Q1) | per Q1 |
| CONV_2D, 1×1 dense | weighted sum | `Resident9::dot` (SM9 masked pair) → i32 + int32 bias → one requant into a Codec9 lane | 1 |
| DEPTHWISE | per-channel spatial filter | `PmMac` element-wise over the taps, one shared scale per lane → requant | 1 |
| RELU | rectification | the requant clamp | 0 |
| PRELU | two-slope gate | per-sign multiplier chosen by the sign plane, α folded offline into the negative one | 1 |
| ADD (residual) | carry information past a block | lift both inputs into i32 at a common scale with an exact ratio, or fold the skip into the consumer's accumulator, then requant once | 1 |
| PAD | spatial and channel zero-extension | write **+0** (P1M0), never the sentinel | 0 |
| MAX_POOL | downsample the skip path | `max_pm` (order is invariant under the code) | 0 |
| CONCAT, RESHAPE, TRANSPOSE, SLICE | layout | views; CONCAT needs the producers' scales unified offline | 0 |
| LayerNorm ×8, radius norm | remove scale: a per-token calibration | exact N, S, Q (`PowerSums`); V = N·Q − S² exact (`jc::stats`); y = round(a/√b) correctly rounded by an integer sqrt plus one exact square comparison | 1 |
| LOGISTIC (B: 52 scores; L: 1) | bounded score | a monotone boundary table on the i32 logit (255 thresholds, read by compare) gives the score code; the *decision* needs no σ (compare the logit with logit(t)) | 1 |
| detector classificators | rank and threshold 896 anchors | `cmp_pm` against an offline threshold code | 0 |
| regression heads (boxes, 478×3 landmarks) | sub-pixel coordinates on a 128/256 grid | **keep the i32 accumulator as the exit**; a lens reads (acc, scale) in place; at most one conversion at the consumer | 0 in-graph |

**Where a value genuinely leaves u8, and why:**

1. **The accumulator.** "Accumulation may widen", and the next requant restores the u8 code.
2. **Regression heads.** A u8 code is too coarse (~1 px steps) for the task's sub-pixel coordinates.
3. **The data-dependent 1/σ of LayerNorm and the radius norm.** Its argument spans many octaves. It stays in integers, but as a value with a mantissa and an exponent.
4. **The consumer boundary.** At most one conversion, at the end.
5. **The offline bake.** Cold, out of the fold, reported in µs, not gated.

No cosine, atanh or Fisher z occurs in any of the three graphs. Comparing in Fisher-z space belongs to the comparison lane (helix `DistanceLut`), not to these graphs' compute.

## Crosswalk and exploration map

Grades: `V` VERIFIED-IN-CODE, `C` CLAIMED, outside grades as given. Bridge verdict: OPP / WE / DROP. Firewall verdict: PASS / CONFLICT (seam named) / TRAP.

| # | idea | inside surface | outside | bridge | firewall | **verdict** |
|---|---|---|---|---|---|---|
| 1 | resident Codec9 activations, one requant per layer, zero point 0, ±255 | `resident.rs:240-338`, `simd_fixedpoint.rs:95-217` (V); EasyOCR 38/38 exact, 1 encode + 2 decodes (entries 2026-12-05) | Jacob 1712.05877 (SECTION-READ) | OPP | PASS: the clamp writes via `encode_touched` | **ADOPT-AFTER-Q1** (today's lane reads one-byte i8 weights, `resident.rs:273`; gated on P5/P20) |
| 2 | depthwise conv on `PmMac` | `pm.rs:1082-1307` (V); depthwise kernel ABSENT | DFQ 1906.04721 (SECTION-READ) | OPP | PASS | **ADOPT-AFTER-Q1** (`PmMac` multiplies u8 magnitudes, i.e. one-byte weights) |
| 3 | per-channel weights + bias correction; CLE across plain ReLU only | offline | DFQ (SECTION-READ) | WE | PASS | **PROBE** P3 |
| 4 | MSE/percentile clip instead of max-abs | offline | ACIQ 1810.05723, AdaRound 2004.10568 (SECTION-READ) | WE | PASS | **PROBE** P4 |
| 5 | weight width: one byte vs 3 limbs (+ i64 epilogue) | SM9 pair, B scan (V); limbs ABSENT | BFP/MX (SECONDHAND) | WE | CONFLICT: one byte needs a named operator DECISION per layer; limbs comply | **PROBE** P5, then operator decision |
| 6 | blendshape ±255 weight floor (0.027 max score error) | old-session sim (C) | — | WE | CONFLICT: not re-run | **PARK**, folded into P5 |
| 7 | PReLU as a per-sign multiplier epilogue | `mul_pm`, `lift_xor` (V); kernel ABSENT | TFLite activations.cc (SECTION-READ, Apache-2.0) | OPP | PASS in the fused form only | **PROBE** P7 |
| 8 | residual ADD, one rounding | `add_sub_i8` (V, not resident) | TFLite add.h (SECTION-READ) | OPP | CONFLICT: TFLite rounds 3×; seam = exact-ratio common scale or fold into the consumer | **PROBE** P8 |
| 9 | CONCAT / MAXPOOL shared scale | `max_pm` pool (V) | LiteRT spec (SECTION-READ) | OPP | MAXPOOL PASS; CONCAT seam = unify scales offline | **PROBE** (inside P8) |
| 10 | PAD as +0 lanes | `codec9.rs:175-185` (V) | — | OPP | PASS; a memset would write the sentinel. P16: with the centred input code, +0 padding is also what makes the conv #1 fold exact | **ADOPT-NOW** |
| 11 | integer LayerNorm | `PowerSums` `simd_masking_ops.rs:2325-2386`, `jc::stats` `stats.rs:1240-1285`, `isqrt` `rolling_floor.rs:89-127` (V); integer rsqrt → multiplier ABSENT (`quantize_multiplier(f64)`, `simd_fixedpoint.rs:196`, V) | I-BERT 2101.01321, I-ViT 2207.01405 (SECTION-READ) | OPP | CONFLICT: SRDHM + shift rounds 2×; seam = correctly rounded a/√b | **PROBE** P11: the mechanism is ALREADY-HAVE (see the amendment below); only the table contents and the rounding count are open |
| 12 | radius normalisation (blendshape entry) | as row 11 | — | OPP (collapses into 11) | as row 11 | **PROBE** P12 |
| 13 | LOGISTIC score as a table | `lut9` W5, `lut_u8` W3 (V); int8 LOGISTIC ABSENT | TFLite LUTPopulate (SECTION-READ) | OPP | CONFLICT: requant then table = 2×; seam = boundary table in the accumulator domain | **PROBE** P13 |
| 14 | decisions on codes (logit threshold, argmax); IoU by integer cross-multiply | `cmp_pm` `pm.rs:726-787` (V), not wired | Stevens/Krantz (SECONDHAND); BlazeFace 1907.05047 (READ-IN-FULL) | OPP | PASS | **ADOPT-NOW** |
| 15 | regression heads exit as i32 accumulator + lens | resident conv always requants (V); exit ABSENT | LiteRT I/O (ABSTRACT-ONLY) | OPP | CONFLICT: allowed as a named terminal, read through a lens; an f32 buffer is oracle-only | **PROBE** P15 |
| 16 | fold the input affine; decode TFLITE_METADATA | — | Jacob BN folding (SECTION-READ) | OPP | PASS; the decode is done and matches (P16, two runs) | **ADOPT-NOW** (was PROBE P16; the fold is exact in code space with `c = 2p−255` and +0 padding) |
| 17 | companded (tanh / μ-law) codes in the compute lane | PmMac shared-scale contract (V) | Miyashita 1603.01025 (SECTION-READ) | DROP | TRAP | **SKIP** (conflicts with the anchor) |
| 18 | Fisher z / LUT distance as a comparison lane | helix `DistanceLut` (read in full) | PQ ADC (SECONDHAND) | DROP here | PASS out of graph | **SKIP** (not in these graphs) |
| 19 | "LUT9 99 % / LUT8 84 %" | none | none | DROP as evidence | TRAP | **SKIP** as evidence; kill probe P19 |
| 20 | task-metric gate on real faces with a naive-u8 floor | `run_f64` oracle (V); no face images | BlazeFace metric (READ-IN-FULL) | OPP (gate) | CONFLICT: licence and biometric data seam (below) | **PROBE** P20 (gates P3/P4/P5) |
| 21 | published int8 face models as comparator | — | MediaPipe models page (SECTION-READ); Qualcomm card unread | WE | PASS, lead only | **PARK** |

**Counts:** ADOPT-NOW 3 (10, 14, 16; row 16 moved from PROBE after P16) · ADOPT-AFTER-Q1 2 (1, 2) · PROBE 11 (3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 20) · PARK 2 (6, 21) · SKIP 3 (17, 18, 19). "ADOPT-NOW" here means firewall PASS and small; nothing is built until the operator chooses.

### The convergent shape (bridge architect)

Corrected by the second premise gate (PREMISE-SPLIT on the map), which found three signatures under one name:

- **Rows 7, 8 and 9 are one requant epilogue.** Its multiplier is fixed offline and selected by channel, sign (PReLU) or input (ADD/CONCAT). Row 1 joins once Q1 is decided. The smallest adoption lifts the inline epilogue in `resident.rs:294-297` into one function taking that selector and the clamp, with zero point 0 and ±255.
- **Rows 11 and 12 are a separate run-time operator.** The correctly rounded integer a/√b *replaces* the requant step for LayerNorm and the radius norm, with its own single rounding. It does not feed a data-dependent multiplier into the epilogue: that route would bring back the double rounding row 11 rejects.
- **Row 15 is a terminal, not an epilogue.** The value leaves u8 there.

**Amendment (operator correction relayed by the parent session, both precedents read here):** "one scalar per row, read from a table, feeding the multiplier" is not a new mechanism. It is built twice:

- the closure matrix §13 magic-table divisor (`⌈2^16/d⌉` is one `lut_u8` read indexed by the divisor's own code, feeding `mul_high` and rounding; `codec9-closure-matrix.md` §13);
- the D-TFLP-4 softmax per-row reciprocal (row sum → `GetReciprocal` → `RoundingDivideByPOT`; `d-tflp-tflite-palette-polyfill-capstone-v2.md:64-80`).

Integer LayerNorm is the same pattern with 1/√V in the table instead of 1/d. γ, the output scale and the ReLU clamp fold into the same requantization, as ReLU already does (`clamp(mbqm(acc)+zo)−zo`, entry 2026-12-05 resident). Row 11's mechanism is therefore **ALREADY-HAVE**. What is new is the table contents and their exhaustive f64 check.

**OPEN, not settled by the precedent: the rounding count.** The precedent route rounds the stored reciprocal and then rounds again at the requantization (twice). The firewall seam above (correctly rounded a/√b) rounds once. P11 measures whether the difference ever moves an output code.

The offline bake is the second collapse: rows 3, 4, 5 and 16 are one cold calibration pass. **Q1 is a decision about the bake, the frame:** the bake fixes the weight width (one byte, ±255, or limbs), and the lane only consumes it.

### Pre-registered probes (falsifier designer; truth = `run_f64`; LSB = one output code)

| id | measurement | kill | cost |
|---|---|---|---|
| P16 | decode NormalizationOptions from the three TFLITE_METADATA buffers; fold check on conv #1 | decoded ≠ assumed affine → every noise-input sim premise is void | S |
| P19 | `git log -S/-G` "99%"/"84%" across lance-graph, ndarray, thinking-engine; recompute "% codes equal to f64" for lut9 vs lut_u8 on the blendshape corpus | 0 hits and not within ±2 pp → claim REJECTED | S |
| P7 | 69 PReLU sites, per-sign multiplier vs f64 per channel | any channel > 1 LSB | S |
| P8 | 50 residual ADDs (+CONCAT), one-rounding seam vs f64 | > 1 LSB or any headroom saturation | S |
| P13 | logistic boundary table vs requant→table | table max error > 1/256 + 1e-6 | S |
| P14 / P15 | flips of logit-code threshold; px error of i32 exit vs u8 exit | a flip > 1 LSB from threshold; i32 exit mean error > 0.05 px above f64, or a u8 exit within 0.1 px (then the exit idea is unneeded) | S |
| P12 | radius norm: relative scale error | > 2^-15, or score error > 0.005 | S |
| P11 | 8 LNs × 67 rows: integer LN vs f64; eps inertness (scale the input by 2^-k until eps moves a code) | any output > 1 LSB or score > 0.01; eps must change a code at some k | M |
| P3 / P4 | P20 metrics: per-channel ± CLE + bias correction; max-abs vs MSE clip | < 10 % of the gap closed; improvement below the spread of 3 calibration splits | M |
| P5 | per layer: only that layer at 1 byte (rest f64), P20 delta | if every 1-byte layer passes P20, drop limbs; else limbs where a layer fails | L |
| P20 | ≥ 50 licence-checked faces through the cascade detect → crop → landmarks → blendshapes. Gates: IoU ≥ 0.95, same winner; landmarks ≤ 0.5 px mean / ≤ 2 px max; blendshape ≤ 0.01. Floor: naive per-tensor max-abs u8 PTQ | any lane worse than the floor on any metric is rejected; if the floor passes everything, the gates are too loose | L |

Every probe carries a can-fire / can-stay-silent pair in the falsifier record (e.g. P20: a 4-bit naive floor must fail at least one gate; an f32 re-ordered lane must pass every gate).

Order: P16 and P19 (no images), then the S probes, then P11 once the fixture is present, then P20.

## Seams and blockers

- **Face images (P20).** Use a set with a permissive licence and model releases. CelebA, 300W and FFHQ are non-commercial or research-only. Images are biometric data, so:
  - they stay in the scratchpad only;
  - they are never committed, uploaded or sent to an external service;
  - only SHA-256 hashes and metrics are committed.

  Report accuracy plus ns per op. A whole-cascade wall time would come out in ms, which is a failed gate.
- **The blendshape fixture (P11, P12, P6) is not in this container.** `tests/blendshape_v2.rs` expects `fixtures/blendshape_v2/`, which `tools/blendshape_oracle.py` generates from the myth repository's oracle fixture. A `find` across the filesystem found 0 copies. Synthetic point clouds may not stand in for it. **Source located** (relayed by the parent session, not yet fetched): AdaWorldAPI/myth main, `tests/fixtures/blendshape-v2-oracle/` (inputs, LiteRT and numpy outputs, `generate.py`) and `tests/fixtures/blendshape-v2-bridge/` (with SHA receipts in `IMPORT.md`).
- **The sentinel law.** Every write site (rows 1, 10, 13, 16) needs a test that a touched zero never becomes P0M0.
- **Licence.** TFLite and gemmlowp concepts are Apache-2.0: reimplement them from the spec, never paste code. No new crate is needed.

## PRs

- **#2380, #2381, #2382 and #2383** stay as the oracle and evidence lanes (EXO-630). They are not extended.
- `face_models_oracle.py run_f64` is the truth for every probe.

## Wave 2 addendum: splat3d, pillar, jc and blasgraph (operator input relayed by the parent session)

The operator asked: "our gaussian splat spatial blasgraph 3dgs and JC crate and ndarray pillars have more math". Three more read-only Opus scouts harvested it:

- ndarray `hpc/splat3d/*` and `hpc/pillar/*`;
- lance-graph `crates/jc/src/*` and `graph/blasgraph/*`;
- four ndarray knowledge docs (3DGS, jc consolidation, bgz/jc synergies, splat cascade).

Each scout names its read coverage, including the files it skipped (`sh.rs`, `ply.rs`, `lattice_signature`, `tree_balance`, `ogit_lattice`, `sparse.rs` bodies, the second half of `ops.rs`, and the t-test bodies).

**Headline.** All of this math is f32 or f64. The scouts found no integer, fixed-point or Codec9 version of the EWA sandwich, of the SPD inverse square root, of temporal smoothing, of requantisation, of depthwise, of PReLU, or of NMS or box blending. No crosswalk verdict changes. The new rows below concern certification and the gate statistics.

| # | idea | inside surface (grade) | numeric domain | bears on | relation / verdict |
|---|---|---|---|---|---|
| 22 | exact integer variance numerator | `jc::stats` `anova_from_power_sums` / `eta_squared_from_power_sums` (`stats.rs:1223-1291`, V): `n·Σx² − (Σx)²` in checked i128 | i32 in, i128 exact | row 11 | ALREADY-HAVE (confirms row 11's sums step) |
| 23 | per-layer scale and bias from one fold | `jc::stats` cross-moment slope, intercept and R² (`stats.rs:1318-1408`, V) | i32 in, f64 ratio | P5 | PARTIAL: regress lane codes on the oracle requantised to the same grid. Slope ≠ 1 is scale error, intercept ≠ 0 is bias. No rows are decoded. **PROBE** inside P5 |
| 24 | outlier-dominated channel flag | `extreme_deviation_from_power_sums` (`stats.rs:1501-1541`, V) | exact compares, f64 G | P4 | PARTIAL: flags channels where max-abs calibration is driven by one outlier. **PROBE** inside P4 |
| 25 | bias-aware agreement of the lane and the oracle | `jc::reliability` ICC(2,1) / ICC(3,1) / Spearman (`reliability.rs:94-292`, V) | f64 | P20 | PARTIAL: ICC(2,1) counts systematic bias as disagreement. It is a companion to the px gates, never a substitute. **PROBE** inside P20 |
| 26 | independent-twin certification pattern | ndarray Pillar-12 `splat_invariants` (independent re-derivation, point-by-point CI comparison, closed-form invariants) and `prove_runner` (`SplitMix64`, `PillarReport`, `certified()`), V | f32 | P7, P11, P13, P20 | ALREADY-HAVE as a pattern. Swap in `run_f64` as the twin and use an exact-integer invariant (e.g. V = N·Q − S²). Its pass-*rate* semantics do **not** transfer: a u8 lane gates on "max \|code − oracle code\| ≤ 1 over all inputs". Pillar-12 has no can-fire test; ours must |
| 27 | separate-term error ledger | ndarray `depth_cert::RenderDepthCertificate` (seven separate error terms, `repr(C)`), V | f32 | P20 | NEW use: one term per requant rounding along the cascade. Its default total bound is `INFINITY`, which passes everything until set |
| 28 | encode/decode idempotence harness | `jc::drift::reencode_drift` / `delta_summary` (`drift.rs:96-257`, V) | f32 closure, f64 error | rows 1 and 10, sentinel law | PARTIAL: ready harness for encode(decode(encode(x))) == encode(x) |
| 29 | non-greedy NMS as a mask fold | blasgraph has a Boolean semiring, but `GrBMatrix` holds only 16-Kbit `BitVec` and clones per product (`matrix.rs:16-222`, V); greedy NMS is sequential | — | row 14 | NEW, outside blasgraph: "suppress i if some higher-scoring j has IoU > t" is an OR-reduce over u64 mask words, with IoU by integer cross-multiply. **PROBE** (new P29) |
| 30 | landmark geometry (crop→frame affine, ROI rotation from the eye corners, 1.5× expansion) | splat3d `project.rs` has only a perspective pinhole with J Σ Jᵀ, f32 (V); 2D affine, rotation from two points and box scaling ABSENT (closed scope) | — | MediaPipe calculators outside the three graphs | NEW, out of graph: **PARK** |
| 31 | SPD inverse square root (Köstenberger) | jc `koestenberger.rs:134-196`, private, f64 `powf` (V); ndarray Pillar-7.5 has sqrt only | f64 | rows 11 and 12 | **SKIP**: LayerNorm and the radius norm need a scalar 1/σ, not matrix whitening |
| 32 | temporal landmark smoothing (one-euro) | ndarray `temporal_sandwich` is a covariance sandwich over motion bands, not a filter; jc `drift` is codec round-trip drift (V) | — | out of graph | ABSENT: **PARK** as NEW work |
| 33 | weighting on a dependent sample | jc `jirak.rs` is `prove()` only; no exported bound (V); the stats t-test p-values assume independence (module doc `stats.rs:44-53`, read) | — | P20, P3/P4 | PARTIAL: p-values are valid per face, not across the 478 dependent landmarks of one face. Jirak is the citation, but no API exists |

**Consequences for the map.** None of the existing 21 verdicts changes.

- Rows 1, 2, 7, 8, 11, 12, 13 and 15 gain no integer-valued code from this scope.
- Row 17 (SKIP) is strengthened. The workspace's own u8 splat proposal, `SigmaCodebook` (`open-ideas-fetch-v1.md:170-190`), went the codebook-index route, so it cannot enter PmMac lanes.
- **Wave-2 counts:** ALREADY-HAVE 2 (22, 26) · PROBE-inside-existing 4 (23, 24, 25, 28) · PROBE new 1 (29) · NEW use 1 (27) · PARK 2 (30, 32) · SKIP 1 (31) · PARTIAL note 1 (33).

**Lessons carried from prior art** (not new rows):

- The P20 gates (IoU ≥ 0.95, ≤ 0.5 px, ≤ 0.01) are pre-registered and **uncalibrated**. A documented-arbitrary threshold that is enforced is not documented-arbitrary (PP-13 verdict, ndarray `pp13-brutally-honest-tester-verdict.md:23-30`).
- An absolute-eps gate on a shrinking scale fails structurally. Pillar-6 and Pillar-8 measured this (ndarray PP-13 verdict, `:14-30`). It bears on P11's eps-inertness check.
- "EXACT" labels on the f32 splat substrate are contradicted by a measured 9.76e-5 route disagreement. Exactness is claimed here only for the integer paths.

**Pre-existing defects seen in ndarray** (outside this work, recorded so they are not copied):

- `PILLAR_8_PSD_THRESHOLD = 0.0` (`pillar/temporal_sandwich.rs:59`, read here): the gate cannot fail.
- Pillar-6's PSD-rate constant 0.10 against its documented ≥ 0.999 (`ewa_sandwich_2d.rs:38,53,157`, scout-read).
- Pillar-7.5's 1e-3 constant against its documented 1e-5 (`koestenberger.rs:17,44,214`, scout-read).
- Pillar-15 and Pillar-16 return `passed = true` as DEFERRED placeholders. Only `certified()` should be trusted.

## Image-free probe results (operator: "run the image-free probes first")

**Setup.** The probes run in the session scratchpad and nothing is committed (`probes/harness.py`, `p_cnn.py`, `p_bs.py`).

- **Truth:** the PR #2382 float64 oracle (`face_models_oracle.py run_f64`), loaded with the LiteRT import stubbed out.
- **Inputs:**
  - Detector and landmarks use the oracle's seeded uniform-noise images. These give op-level LSB checks only and support no task metric.
  - The blendshape model uses the myth fixture `tests/fixtures/blendshape-v2-oracle/inputs_67x146x2.f32`: 67 real landmark vectors, SHA-256 `6d84a57a…` (verified).
- **Integer requant:** a reimplementation of the gemmlowp/TFLM double-rounding contract (`SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT`), with codes at zero point 0 and ±255.
- **Activation scales:** max-abs over the probe inputs.

| probe | result | kill | can-fire / stay-silent | verdict |
|---|---|---|---|---|
| **P16** input normalisation | `TFLITE_METADATA` decoded: detector `NormalizationOptions` mean 127.5 / std 127.5 (range −1..1); landmarks mean 0 / std 255 (0..1). Outputs are named `face_landmarks`, `presence`, `tongue_out` (order 0/1/2). The blendshape model has no metadata | decoded ≠ assumed | — | **matches the assumed affine**; the old "input normalisation OPEN" and "which output is tongue_out" are closed |
| P16 fold check | conv #1 on integer pixel codes (detector `c = 2p − 255` at scale 1/255; landmarks `c = p`), zero padding = code 0: max rel err vs f64 **2.2e-16 / 2.5e-16** | > 1e-12 | can-fire: folding the offset into the bias while zero-padding raw pixels gives **0.62** rel err (pads x = −1 instead of 0) | **PASS**. The fold is exact only with the centred code. Raw u8 pixels plus zero padding are wrong at the borders |
| P16 independent run (parent session; CLAIMED: scratch script, not in repo; numbers relayed on EXO-631) | same decode: detector mean 127.5 / std 127.5, stats [−1, 1], outputs `raw boxes/keypoints`, `scores`; landmarks mean 0 / std 255, stats [0, 1], outputs `face_landmarks`, `presence`, `tongue_out`; blendshapes no metadata. Output mapping: Identity_2 = `tongue_out` (the in-model LOGISTIC), Identity_1 = `presence` (a raw logit; MediaPipe applies the sigmoid outside the model). Detector conv #1 (5×5, stride 2, SAME): fold with pad = mean pixel exact (**2e-15**) | decoded ≠ assumed | can-fire: padding with pixel 0 is off by up to **2.55** on 252 of 4096 border outputs (127.5 is not an integer pixel) | **PASS, replicated.** In code space `c = 2p−255` puts normalised 0 on the +0 code, so SAME padding writing +0 lanes (row 10) is the exact fold. Landmarks (mean 0) has no border issue |
| **P7** PReLU per-sign multiplier | 4672 channels × 69 sites × 3 inputs: max **1 code** vs the single-rounding ideal on the same codes | > 1 | can-fire: one shared multiplier (α ignored) is off by up to **510** codes | **PASS** |
| **P8** residual ADD | TFLite-style (two per-input multipliers, left shift 20, output multiplier): max **1 code** (detector, 16 sites) / **0** (landmarks, 34 sites) vs single rounding. Input-scale ratios 1.00–6.21; **0 % are powers of two** under max-abs calibration | > 1 or saturation | — | **PASS** for the TFLite form. The "exact-ratio" seam would need power-of-two scales chosen offline, which max-abs calibration never produces; at ≤ 1 code it buys little |
| P7 / P8 independent run (parent session; CLAIMED: script not in repo, numbers relayed on EXO-631) | run_f64 truth, calibrated on rows 0–7 and measured on held-out rows 8–11 of the synthetic detector / landmarks inputs; operator error only, same input codes. **P7** (69 PReLU sites, 14.5 M codes): no channel > 1 LSB. TFLite-style Q31 per-sign multipliers with 2 roundings put 5.2 % of codes 1 LSB off; with 1 rounding, 182 codes. The pow2-scale route is exact by construction, so its 0 is a consistency check, not a measurement. **P8** (50 residual ADDs, 10.8 M codes): TFLite add.h, 3 roundings, detector 0 / landmarks 6 codes off, worst 1 LSB | P7: > 1 LSB. P8: > 1 LSB **or any saturation** | P8 headroom criterion **fired** on held-out rows: detector 1 code (pow2 scales) / 2 (max-abs); landmarks 2 / 24 (ops 352, 365, 391) | **P7 survives.** **P8: the rounding seam passes, but P8 is killed on headroom as registered.** The cause is calibration margin (8 synthetic calibration rows, max-abs), so it must be re-measured on real faces with P20, together with the P4 clip choice. The CONCAT part of P8 is **not measured** |
| **P14** threshold on codes | detector classificators, 2688 anchors: 0 flips. **The off-by-one can-fire also gave 0 flips**: on noise inputs no logit sits near the threshold | flip > 1 LSB from threshold | can-fire did **not** fire | **INCONCLUSIVE**: needs inputs with logits near the threshold (faces) |
| **P15** head exit | as a u8 code the 478×3 landmark head has step 0.86 px, mean error **0.21 px**, max 0.43 px (output range ±220 on noise); detector regressors step 0.55 | u8 exit within 0.1 px → exit idea unneeded | — | **i32 exit needed**: a u8 exit alone spends 0.21 px of a 0.5 px mean budget |
| P14 independent run (parent session; CLAIMED: scratch script, not in repo; table on EXO-631) | decisions read on codes at t = 0.5 and t = 0.75, on 9-bit codes (max-abs and pow2 scales) and on the i32 accumulator (2^-10, 2^-16): **0 flips**, except one detector flip at **0.41 LSB** on the pow2 9-bit code (within the 1-LSB kill). Synthetic inputs: detector logits −42.9..0.26; presence never comes near its threshold | flip > 1 LSB from threshold | the 2-LSB can-fire produced only **2** flips, both ≤ 0.19 LSB: weak power | **survived, underpowered; re-decide on real faces (P20)** |
| P15 independent run (parent session; CLAIMED: scratch script, not in repo) | i32 exit: mean error **0.001 px** on landmark xy (crop px) and on detector regressors (input px); 9-bit exit: **0.14–0.25 px** mean | i32 exit mean > 0.05 px above f64; a u8/9-bit exit within 0.1 px makes the exit idea unneeded | — | **PASS; row 15 survives** (the i32 exit is needed). Scope is exit coding only; the upstream network quantisation is P5/P20 |
| **P20 first run** (parent session; CLAIMED: scratch harness, not in repo; table on EXO-631. Data: Microsoft Face Synthetics sample, chosen by the operator, licence R-UDA non-commercial research, sample zip SHA-256 `df6eed9e…ab99`; images stay in the scratchpad, never committed) | cascade detector → anchor decode → 1.5× rotated ROI → landmarks → the 146 golden indices → blendshapes; truth `run_f64`. Calibration 30 images, 70 held out; the f64 presence filter leaves **65 faces**. Sanity: GT centroid inside the box 100/100; mesh vs iBUG median 0.041 IOD. Quantised: conv and depthwise inputs and weights only, everything else f64. U8 floor and Codec9 ±255 **fail every gate**. Activations dominate: at 9 bits, activation-only gives median landmark error **3.5 px** vs **0.59 px** weight-only. 13-bit activations pass the blendshape gate (0.0064) but not the detector (IoU min 0.91) or landmarks (worst per-image mean 1.8 px). **Only W16A16 passes every stage gate**: IoU min 0.998, landmarks 0.25 / 1.07 px, blendshape 0.0008. End to end, blendshape error is 0.038 even at W16A16, because crop shifts amplify | IoU ≥ 0.95 and same winner; landmarks ≤ 0.5 px mean / ≤ 2 px max; blendshape ≤ 0.01; floor = naive per-tensor max-abs u8 PTQ | the floor fires (fails every gate) | **Blanket 9-bit is rejected for the cascade.** P5 (per-layer width) is now the decisive next probe, then P3/P4; P14 can be re-run on real near-threshold logits. Not covered: PReLU, ADD, LN and the heads (still f64), real (non-synthetic) faces, the 1000-image sample. Note for P20's end-to-end number: the stage gates were registered per stage; the cascade error from crop shifts is a separate quantity the registration did not gate |
| **P5 per-layer width, blendshape model, through the Codec9 API** (operator: "measure P5 per-layer width through the Codec9 API"; scratchpad `probes/p5_blendshape.py` + Rust bin `lut9probe/roundtrip`) | ONLY one of the 19 CONV_2D layers is coded at a time; the rest of the graph is exact f64. Every round trip is `Codec9Runtime::<TiesEven>::encode_touched_batch` + `decode_batch` (u8 magnitude + ONE presence plane; a touched value rounding to zero, −0.5 included, is +0; −0 only as never-touched; the binary asserts no touched value decodes to NaN). Weights per output channel, scale max\|w\|/255; activation per tensor, scale = max-abs of the calibration rows (0..32) × H; error on the held-out rows (33..66), 52 scores × 34 faces; bias exact. Max score error: **W-only** ≤ 0.0069 at 18 layers, **0.0249 at layer 14** (the first conv, input 146 wide). **A-only H 1.0**: fails at 14 (0.038), 18 (0.049), 39 (0.0104); ≤ 0.0080 elsewhere. **W+A H 1.25**: **10 of 19 pass**; worst 14 0.061, 18 0.037, 39 0.019, 36 0.017, 172 0.0137; the other failures are 0.0102–0.0135 | score > 0.01 (the P20 blendshape gate) | can-fire: layer 14 with its activation scale /4 gives 0.925. Stay-silent: no layer coded gives 0 | **One byte per layer is not enough for this model even one layer at a time.** The two entry convs (14, 18), which consume the coordinate input, fail by 4–6×, consistent with the entry-code width finding (≥ 13 bits). The first mixer block (36, 39) fails by ~2×. The remaining failures are marginal (≤ 1.4×), so they are candidates for a 10–11-bit code. Headroom costs resolution here: H 1.25 is worse than H 1.0 on most layers. Weights are almost free (only layer 14 fails). Scope: blendshape only; P5 for detector and landmarks needs the Face Synthetics images, which are in the parent session's scratchpad, not this one |
| **P5 through PmMac, signs by XOR** (operator: "run P5 through PmMac with xor signs"; scratchpad `probes/p5_pmmac.py` + Rust bin `lut9probe/pm_conv`) | the coded layer is now computed in the P × M domain instead of decode-then-f64: activations and weights as Codec9 lanes (`Codec9Runtime::<TiesEven>`, the same scales as the row above), the 1×1 conv as `abakus::pm::PmMac` folds (lanes = positions in blocks of 64, one accumulator per output channel at scale s_a·s_w[o], `add_mul` over the input channels with the weight code splatted; polarity routed by PmMac as `both & (P_a ⊕ P_b)`, `pm.rs:1124`, never by a float sign), exact i64 sums, then acc·s_a·s_w[o] + bias and the fused activation; rest of the graph exact f64. Inside the binary every lane is asserted equal to a plain i64 dot of the same codes, and every block's touched mask equals its live positions. W+A max score error (held-out): **identical to the decode route at H 1.25 on all 19 layers** (14 0.0607, 18 0.0372, 36 0.0174, 39 0.0189, 58 0.0110, 150 0.0102, 172 0.0137, 178 0.0135; the rest ≤ 0.0098). **11 of 19 pass at H 1.25** (the row above's 10/19 counted the worst of W-only, A-only and W+A; layer 96 passes W+A at 0.0098 but its A-only was 0.0107). **At H 1.0, W+A: 15 of 19 pass**; failing 14 (0.048), 18 (0.049), 39 (0.0117), 172 (0.0118) | score > 0.01 | stay-silent: overriding a conv output with its own f64 value gives 0. The PmMac-vs-i64 and touched-mask assertions are inside the binary and held for every layer | **The P × M arithmetic adds no error:** an exact integer dot with XOR-routed signs equals the f64 dot of the decoded codes, so the width verdict is the code's, not the arithmetic's. **At H 1.0, one byte per layer fails only the two entry convs (4.8–4.9×) and two layers at 1.2×.** Headroom is the larger cost here (11/19 vs 15/19), the opposite of the entry-code finding, because these activations are calibrated on similar faces. Same scope as the row above |
| **Layers 39 and 172 at 10 bits through PmMac** (operator: "measure layers 39 and 172 at 10 bits through PmMac"; scratchpad `probes/p5_pmmac10.py` + Rust bin `lut9probe/pm_conv2`) | **There is no 10-bit lane in the API** (`abakus` has only `pm`; a `Pm` lane is a u8 magnitude + one polarity bit). A 10-bit operand is held as **two Codec9 digit lanes**, \|v\| = 256·h + l (h ∈ {0,1}), both with v's polarity; a zero digit of a written value is +0, so the all-zero never-touched code never appears for a written value. The integer v comes from `Codec9Runtime::<TiesEven>::encode_touched_checked` (`Quantized9::Wide` past 255), saturated at ±511. The dot product is four `PmMac` folds with XOR-routed signs, 65536·S(a_h,w_h) + 256·(S(a_h,w_l) + S(a_l,w_h)) + S(a_l,w_l), combined in i64; every lane is asserted equal to a plain i64 dot. Max score error, held-out, H 1.0 / H 1.25: **39**: A9W9 0.0117 / 0.0189 (reproduces the single-digit row); **A10W9 0.0073** / 0.0085; A9W10 0.0098 / 0.0182; A10W10 0.0062 / 0.0078. **172**: A9W9 0.0118 / 0.0137; A10W9 0.0083 / 0.0094; **A9W10 0.0057** / 0.0066; A10W10 0.0041 / 0.0034 | score > 0.01 | consistency: A9W9 through the two-digit path equals the single-digit PmMac numbers on both layers; the digit-sum vs i64-dot assertion held on every lane | **Both layers pass with one extra bit on one operand**, and the operand differs: layer 39 needs it on the **activation** (A10W9 0.0073; A9W10 only just passes at H 1.0, 0.0098, and fails at H 1.25), layer 172 on the **weight** (A9W10 0.0057). A10W10 passes both at either headroom. With the entry convs at ≥ 13 bits, this gives the blendshape per-layer width map: 15 layers at A9W9, layer 39 at A10, layer 172 at W10, layers 14 and 18 wide |
| **Detector P5, quantiser fix, P3/P4** (parent session; CLAIMED: scratch scripts, not in repo; Face Synthetics; conv and depthwise only; full table on EXO-631) | **(1) Detector P5 re-scored with weighted NMS:** **36 of 37 layers pass alone** (22 of 37 with argmax); all 31 argmax swaps stay inside the f64 top cluster. The only real failure is **op 143** (conv 96→96): IoU min 0.873, keypoints off by up to 3.1 px at 128. Caveat: even in f64 the argmax box differs from the weighted-NMS box (IoU min 0.846), and every cascade probe so far (P20, P5 landmarks, P3/P4) cropped from the argmax box. **(2) Quantiser bug fixed:** landmark ops 462 (tongue) and 465 (presence) are 1-output CONV_2D heads, and the shape rule gave them per-INPUT-channel weight scales. After the fix: landmarks unchanged (0 px); presence Δprob ≤ 0.010 with 0 of 70 flips; tongue Δprob ≤ 0.059. **(3) P3/P4:** per-tensor weights **killed** (worse on every stage); bias correction **killed**; only the pct99.99 activation clip survives, closing about 25 % of the gap on detector and landmarks, blendshape within the spread. With weights-only quantisation the error drops 67–97 % | P5: the P20 stage gates per layer; P3/P4: < 10 % of the gap closed, or improvement within the spread of calibration splits | the argmax-vs-weighted-NMS change is itself the can-fire: 14 layers flip verdict on the scoring rule alone | **The detector needs one byte everywhere except op 143**, once it is scored the way MediaPipe decodes boxes (weighted NMS). The argmax scoring was measuring box-selection ties, not quantisation. **Open:** the cascade probes must re-crop from the weighted-NMS box before their numbers are compared with this row. **Activations stay the binding constraint**, consistent with the blendshape width map above; of P3/P4 only the activation clip is worth keeping |
| **Blendshape entry convs 14 and 18 at 12–14 bits through PmMac** (operator: "measure layers 14 and 18 at 13 bits through PmMac"; scratchpad `probes/p5_pmmac13.py`, same two-digit `pm_conv2` binary as the 10-bit row: \|v\| = 256·h + l, h ≤ 15 at 13 bits, four XOR-signed `PmMac` folds, i64 combine, every lane asserted against a plain i64 dot) | same protocol as the P5 rows (one layer coded, rest exact f64; calibration rows 0..32, held-out 33..66; activation scale max-abs × H / L, weights per output channel max\|w\| / L). Max score error H 1.0 / H 1.25: **layer 14** (146→96, 2 positions): A9W9 0.0483 / 0.0607 (reproduces); A13W9 **0.0246** / 0.0254; A9W13 **0.0386** / 0.0474; **A12W12 0.0039** / 0.0068; A13W13 0.0025 / 0.0030; A14W14 0.0013 / 0.0013. **Layer 18** (2→64, 96 positions): A9W9 0.0490 / 0.0372 (reproduces); **A13W9 0.0021** / 0.0028; A9W13 0.0489 / 0.0366; A12W12 0.0033 / 0.0030; A13W13 0.0021 / 0.0021; A14W14 0.0008 / 0.0014 | score > 0.01 | consistency: A9W9 through the two-digit path equals the single-digit PmMac numbers on both layers; the digit-sum vs i64-dot assertion held on every lane | **The two entry convs fail for different reasons.** Layer 18 needs only a wide **activation** (A13W9 0.0021; widening the weight does nothing, A9W13 0.0489): its input is the 2-channel coordinate tensor, which matches the entry-code finding. Layer 14 needs **both** operands wide: either alone leaves it at 2.5–3.9× the gate, while **A12W12 passes at H 1.0** (0.0039) and A13W13 at both headrooms (0.0025 / 0.0030). **Blendshape width map, complete:** 15 layers A9W9; layer 39 A10W9; layer 172 A9W10; layer 18 A13W9; layer 14 A12W12 (A13W13 for headroom). Same scope as the P5 rows (67 fixture faces, held-out split) |
| **Detector op 143 at 10 bits** (operator: "parent runs op 143"; parent session, CLAIMED: scratch **numpy**, not PmMac; table on EXO-631) | op 143 = CONV_2D [96,1,1,96], 8×8×96 → 8×8×96, feeding ADD 144. Codes: round-half-even, clipped to ±L; activation scale cal·H/L with cal = running max\|x\| = 387.31 over images 0–29; weights per output channel max\|w\|/L; conv in f64 on the integer codes (the same integers the two-digit PmMac split produces). Held out: 65 faces in images 30–99 (f64 landmark presence > 0). Gate: a face detected on all 65 and weighted-NMS IoU ≥ 0.95 against the f64 weighted-NMS box. IoU min / keypoint mean / max px @128, H 1.0 · H 1.25: **A9W9** 0.911 / 0.81 / 2.38 · 0.873 / 0.85 / 3.09 (reproduces the P5 row); **A10W9** 0.933 / 0.48 / 1.59 · 0.937 / 0.54 / 1.67; **A9W10** 0.926 / 0.68 / 1.95 · 0.892 / 0.74 / 2.49; **A10W10 0.961** / 0.36 / 1.12 · **0.960** / 0.42 / 1.32 | IoU min < 0.95 or a face lost | no face lost in any arm; all argmax swaps (4–8) stay inside the f64 top cluster | **Only A10W10 passes, at either headroom.** Each operand alone recovers about half of the A9W9 shortfall, so op 143 needs one extra bit on **both**. **Not yet through PmMac:** the arithmetic was f64 on the integer codes. The blendshape rows showed the PmMac route equal to that on the same codes, so the numbers should transfer, but that is an inference here, not a measurement. Reproduction recipe received (dataset URL and SHA, preprocessing, 896 anchors, decode, weighted-NMS rule, calibration and held-out selection), so a PmMac rerun is possible from this session. **Detector width map:** 36 of 37 layers A9W9; op 143 A10W10 |
| **Op 143 through PmMac, on 65 and on all 70 faces** (operator: "rerun op 143 through PmMac", "count all 70 faces for the detector gate"; (a) parent session, CLAIMED, the two-digit `pm_conv2` binary on its 65; (b) this session, scratchpad `probes/op143_pmmac.py` + `lut9probe/pm_conv2`, Face Synthetics sample fetched here, SHA-256 `df6eed9e…ab99` verified, parent's recipe) | (a) 65 faces: identical to the numpy row above at every arm; the digit-sum vs i64-dot assertion held on 65 × 64 × 96 × 8 arms, 0 failures. (b) here: calibration max\|x\| = **387.31** (equals the parent's); f64 detects a face on **70/70** held-out images; identity override gives IoU 1.000000. **The gate counts all 70 f64-detected faces (operator decision)**; on 70, IoU min / keypoint mean / max px, H 1.0 · H 1.25: A9W9 0.865 / 0.83 / 2.73 · **0.8733** / 0.87 / 3.09 (equals the parent's); A10W9 0.915 · 0.930; A9W10 0.879 · 0.887; **A10W10 0.920 · 0.946 (FAIL)**; A11W10 **0.953** · 0.948; A10W11 0.922 · 0.924; **A11W11 0.960 · 0.951 (PASS both)**; A12W12 0.982 · 0.951; A13W13 0.963 · 0.990. No face lost in any arm | IoU min < 0.95 or a face lost | consistency: (b)'s A9W9 at H 1.25 and calibration equal (a)'s; the 5 extra faces (f64 landmark presence ≤ 0) carry the minimum at the other arms | ⊘ **The 70-face gate rule is superseded** (operator, 2026-12-15: "use the 65 faces for the detector gate"); the governing verdict is the 65-face row below (A10W10). Kept as context: **On all 70 faces op 143 needs A11W11** (A10W10 passed only on the presence-filtered 65). The activation bit matters more (A11W10 passes at H 1.0, A10W11 never). The IoU minimum is not monotone in width (A13W13 0.963 < A12W12 0.982 at H 1.0): weighted-NMS cluster membership is discrete, so one face's worst case jumps; keypoint error falls monotonically |
| **Detector P5 on all 70 faces through PmMac** (operator: "rerun detector P5 on all 70 faces"; scratchpad `probes/det_p5_pmmac.py` + new Rust bin `lut9probe/pm_layer`) | all 37 CONV_2D / DEPTHWISE_CONV_2D layers, one at a time at **A9W9**, the rest exact f64. Conv: oracle `windows` patches (ky, kx, ci order) × weights, one `PmMac` per output channel; depthwise: one `PmMac` per channel over its taps. SAME padding enters as value 0, encoded as touched +0. `Codec9Runtime::<TiesEven>` codes; every lane asserted against an i64 dot; every block's touched mask equals its live positions. Activation scale max-abs of the layer input over images 0–29 × H / 255; weights per output channel (conv) or per channel (depthwise) / 255. **H 1.0: 36 of 37 pass** (only op 143 fails, 0.865); **H 1.25: 35 of 37** (op 143 0.873 and **op 82**, conv 64→72 at 16×16, 0.926). Every other layer ≥ 0.9588 (H 1.0) / ≥ 0.9590 (H 1.25); no face lost | IoU min < 0.95 or a face lost | consistency: op 143 inside this run equals the standalone run (0.8649 / 0.8733) | ⊘ 70-face rule superseded; see the 65-face row below (op 82 passes there). Kept as context: **The detector runs at one byte per layer everywhere except op 143** (A11W11) at H 1.0; at H 1.25 op 82 also fails, so for this model H 1.0 is the better scale rule, as on the blendshape model. The parent's 36/37 (65 faces) holds on all 70 at H 1.0 |
| **Encode finding: Codec9 rounded twice (f32 division), FIXED in ndarray** (parent session found it in the PmMac op-143 run; verified and fixed here: ndarray draft PR #458, branch `claude/codec9-exact-single-rounding`) | `encode_with_scale` computed `R::round(value / scale)` with the division in f32. Weight op 143 out 25 / in 72 (bits `0xbd7d2000`) at scale max\|w\|/511 (bits `0x394542a1`): exact quotient **−328.500008** (Fraction arithmetic, with the API's own f32 scale), f32 quotient exactly −328.5, `TiesEven` → −328 instead of −329; at W10 it moved 1754–3906 accumulators in one channel; task metrics unchanged to 4 decimals. Fix: `quantize_exact::<R>` rounds the exact rational once (f64 below 2^27, with a proof in its doc comment; `Rounding::div_round` on the f32 mantissas past 2^27) | regression test + 200 000-pair sweep fail on the old code | disables: floor on the exact path → red; f64 path for all quotients → red (constructed false ties past 2^27); exact path everywhere → green | **"At most one rounding" now holds in the Codec9 encoder**, not only in the probes. Open: Codec8 encodes the same way (f32 `value / scale` then round). **Merged** as ndarray #458 (`abd04237`); the parent's #459 adds a u64 branch past 2^27, bit-identical on its sample, still open. The parent session's position: Codec8 stays as it is, held to TFLite/ONNX f32 parity |
| **Detector gate rule: the 65 presence-gated faces** (DECISION, operator, 2026-12-15, in this session: *"use the 65 faces for the detector gate"*; the same rule was given in the parent session) | the detector gate counts the held-out images 30–99 whose f64 landmark presence is > 0.5: all except **61, 71, 80, 81, 85**. The f64 weighted-NMS detector still finds a box on those five (scores 0.61–0.81, clusters of 4–11 anchors), but the landmark model rejects them | — | — | SCOPE: every detector-gate verdict in this entry. BASIS: per-image IoU (parent, CLAIMED): on 70, A10W10 fails only on 85 (H 1.0, 0.920) and 61 (H 1.25, 0.946), and image 61 causes both non-monotone steps of the 70-face ladder. REVISIT WHEN: the cascade gate is redefined end to end (a no-face image is then a detector false positive, which this gate does not score) |
| **Op 143 through PmMac on the 65 faces** (this session; scratchpad `probes/op143_pmmac.py` with the 65-image list, `lut9probe/pm_conv2`) | same run as the 70-face row (calibration 387.31; identity override IoU 1.000000), scored on the 65. IoU min / keypoint mean / max px, H 1.0 · H 1.25: A9W9 0.9110 / 0.80 / 2.38 · 0.8733 / 0.85 / 3.09; A10W9 0.9328 · 0.9370; A9W10 0.9258 · 0.8916; **A10W10 0.9613 / 0.36 / 1.12 · 0.9603 / 0.42 / 1.32 (PASS both)**; A11W10 0.9534 · **0.9475 (FAIL)**; A10W11 0.9530 · 0.9584; A11W11 0.9604 · 0.9507; A12W12 0.9888 · 0.9867; A13W13 0.9905 · 0.9895. No face lost | IoU min < 0.95 or a face lost | consistency: every arm the parent ran (A9W9, A10W9, A9W10, A10W10, A11W10, A11W11, A12W12, A13W13) equals its 65-face numbers (CLAIMED, EXO-631) to 3 decimals; A10W11 is new here | **Op 143 needs A10W10** under the 65-face gate. **Detector width map: 36 layers A9W9, op 143 A10W10.** The ladder is not monotone on faces either: A11W10 fails at H 1.25 and A11W11 sits below A10W10, set by image 76 (parent, CLAIMED). With a 0.95 IoU-min gate the verdict from about 10 bits up is within cluster-membership noise, so A10W10 is the narrowest passing width, not a margin |
| **Detector P5 on the 65 faces through PmMac** (this session; scratchpad `probes/det_p5_pmmac65.py`, `lut9probe/pm_layer`, same protocol as the 70-face row) | all 37 conv / depthwise layers, one at a time at A9W9, the rest exact f64. **H 1.0: 36 of 37 pass; H 1.25: 36 of 37 pass**; the only failure is op 143 (0.9110 / 0.8733). Every other layer ≥ 0.9634 (H 1.0) / ≥ 0.9609 (H 1.25); thinnest: op 6 (0.9634, H 1.0), op 14 (0.9609, H 1.25). No face lost | IoU min < 0.95 or a face lost | consistency: op 143 equals the standalone 65-face run | **The detector runs at one byte per layer except op 143, at both headrooms.** Op 82's H 1.25 failure on 70 (0.926) came from the no-face images; on the faces it passes (0.9793). Replicates the parent's 36/37 through PmMac |
| **Cascade re-crop from the weighted-NMS box** (parent session; CLAIMED: scratch scripts, Face Synthetics sample, conv and depthwise only; 65 faces; tables on EXO-631) | **Landmarks P5** (one layer at Codec9 width; gate per-image mean ≤ 0.5 px, max ≤ 2 px at 256): 62 of 106 layers pass alone; ops 462 and 465 (tongue / presence heads) move no landmark, so **60 of 104 informative layers pass**. All 14 stem layers fail (ops 2–60, the 8- and 16-channel stage); worst op 21 (conv 16→8): median 1.42, worst 11.4, max 44.5 px. Later failures: mostly 3×3 depthwise in the 64-channel blocks (ops 255–453; op 335 max 27.2 px), four 128→64 projections (212, 225, 238, 251), and the landmark head op 468 (worst 0.90, max 2.97 px). **P20:** the detector gate now passes at C9A13 (0.957), W255only (0.958), A13only (0.993), W13A13 (0.979), all of which failed under argmax; the landmark gate passes only at W16A16; end-to-end blendshape error at W16A16 is **0.033** (gate 0.01, fails). **P3/P4** (3 calibration splits, n = 26 faces in images 70–99): base det 1−IoUmin 0.085 ± 0.004 (0.20 under argmax); per-tensor weights **killed** (0.143); bias correction survives on det only; pct99.99 clip survives on landmarks (median 2.43, worst 8.67 px); MSE clip survives on det, lm median and bs, with lm worst worse (28.0); pct99.9 killed; weights-only closes 69–96 % | P5: per-layer stage gates; P20: stage gates; P3/P4: < 10 % of the gap closed or within the split spread | the argmax→weighted-NMS change moved the P3/P4 survivor verdicts, consistent with n = 26 | **The landmarks model is the width bottleneck**: its stem fails at one byte layer by layer (up to 44.5 px), where the detector fails at one layer and the blendshape model at four. **Activations remain the binding constraint** (weights-only closes 69–96 %). No P3/P4 lever passes a stage gate at 9-bit activations. The cascade's end-to-end error stays above the blendshape gate even at W16A16, from crop shifts, as before |
| **P11** integer LayerNorm (8 sites, 17 rows, 844 288 values) | A, correctly rounded a/√b (one rounding): max **1 code**, 0.074 % differ. B1, per-token Q31 multiplier + `mbqm` (precedent, two roundings): **identical to A**. B2, 8-bit-mantissa rsqrt table: max 1 code, **5.3 %** differ | > 1 | can-fire: L1-deviation LayerNorm is off by **16** codes | **PASS** (A, B1). **The one-vs-two-rounding OPEN is closed: no code moved.** The 0.074 % comes from folding γ offline (K = 8), not from the rsqrt. The table route needs more than 8 index bits |
| P11 independent replication (parent session, full fixture; CLAIMED: script not in repo, numbers relayed on EXO-631) | 8 LNs × 67 rows × 97 tokens × 64 channels = 3 327 488 codes, f64 reference on the same input codes, γ not folded. Single-rounding route (exact N/S/Q, integer sqrt, exact square comparison): **0** codes off. Precedent route (Q31 rsqrt + `mbqm`, two roundings): **1** code off. Precedent route with an 8-bit-index table: 26 698 codes off (0.8 %), each ≤ 1 LSB. Eps moves 103 codes at LN0's real scale | > 1 | — | **row 11 survives its probe.** The rounding-count OPEN is answered on this corpus: the second rounding moved 1 code in 3.3 M, and the table's index resolution dominates. My 0.074 % above came from folding γ offline at K = 8, not from the rsqrt |
| P11 eps inertness | the stored eps (1.0132789612e-6) **already moves a code at the model's own input scale** | must change at some k | — | eps is load-bearing: carry it as an offline integer constant. The routes above did |
| **P12** radius norm | coordinates in 1/64 px fixed point; exact centroid, exact d², `isqrt`, one integer division: relative radius error **3.2e-9**, normalised codes max **1** | > 2^-15 (3.05e-5) or score > 0.005 | — | **PASS** |
| P12 independent run (parent session; CLAIMED: scratch script, not in repo; table on EXO-631) | integer route: exact sums, exact integer sqrt per point, one exact rational rounding at the output. Relative scale error ≤ **5.6e-6** at every pixel step; its 9-bit codes **equal** the f64 codes on the same input. Fed downstream unrounded, the stage meets the 0.005 score gate from a 1/16 px input grid: **3.5e-3** at 1/16 px, **1.0e-3** at 1/64 px | > 2^-15, or score > 0.005 | the score kill **fired**, but from tensor 72 (the network input) as a 9-bit code: at ±255 with s = 2^-7 the score error is **~0.075 even with an exact f64 stage** | **the operator survives.** The score kill is an **activation-width finding at the blendshape entry**, not an operator failure and not grounds for a float island: the input tensor needs a wider entry code (Codec10/11, or two digits). Feeds Q1/Q2 and P5 |
| Blendshape **entry code width** (operator: "measure the blendshape entry code at 10 and 11 bits"; scratchpad `probes/p_entry_width.py`) | only tensor 72 (normalised landmarks after the radius norm and the constant MUL, range −0.82..1.00) is coded, sign-magnitude, round half away, scale max-abs/L; the rest of the graph is exact f64. Score error over 52 scores × 67 rows, max / mean / p99: **9 bits** (±255) 0.0379 / 0.0023 / 0.0175 (at s = 2^-7: 0.0746, reproducing the parent's ~0.075); **10 bits** (±511) **0.0167** / 0.0011 / 0.0089; **11 bits** (±1023) **0.0081** / 0.00055 / 0.0045; **12 bits** (±2047) **0.0034** / 0.00027 / 0.0021; 14 bits 0.0010; 16 bits 0.00023. The error halves per bit | score > 0.005 | can-fire: 6 bits gives 0.219. Stay-silent: an identity override gives 0 | **10 and 11 bits fail the score gate; 12 bits is the narrowest passing entry code** (margin 1.5×). 11 bits passes at p99 but not at max. Scale calibrated and measured on the same 67 rows, so held-out margin is not shown. For Q1/Q2: one Codec9 byte cannot carry this entry; Codec10/11 do not suffice either; a 12-bit code or two digits (two u8 limbs) does |
| Entry code **held-out** (operator: "measure the entry code at 12 bits held-out"; scratchpad `probes/p_entry_heldout.py`, `p_entry_headroom.py`) | **(a) calibrated scale, held-out rows:** max-abs on one half, score error on the other half; 9 splits (halves both ways, even/odd both ways, 5 seeded random). 12 bits passes on 5 splits (0.0033–0.0034) and **fails on 4** (0.0070, 0.0073, 0.0070, **0.0122**); every failing split has 1–3 held-out rows beyond the calibrated max-abs (per-row max \|t72\| ranges 0.82..1.00). 13 bits fails on the same 4 splits (up to 0.0126), so **the failures are saturation, not resolution**. **(b) fixed design range H, no calibration (all 67 rows held-out by construction):** 12 bits H = 1.0 → 0.0040 (1 row saturates), H = 1.1 → **0.0055**, 1.25 → 0.0055, 1.5 → 0.0063, 2.0 → 0.0076; 13 bits H = 1.1 → 0.0021, 1.5 → 0.0032, **2.0 → 0.0044**; 11 bits fails at every H | score > 0.005 | can-fire: calibrating on the 10 narrowest rows gives 0.0615 at 12 bits. In-sample reference 0.0034 | **12 bits does not survive held-out.** It passes only when the calibration set contains the widest row, and with any headroom it is just over the gate (0.0055 at H = 1.1). **13 bits with a fixed range passes with headroom up to 2×** (0.0044 at H = 2.0), needing no calibration at all. A max-abs calibration is the wrong scale rule for this entry (it clips unseen faces); a fixed design range plus 13 bits, or two u8 limbs, is the robust choice. Scope: 67 near-identical fixture faces; P20 re-measures on real faces |
| Entry code at **13 bits held-out** (operator: "measure the entry code at 13 bits held-out"; scratchpad `probes/p_entry_heldout13.py`) | a scale RULE applied to the calibration half, error on the other half, same 9 splits. 13 bits, worst held-out max / splits passing: max-abs **0.0126 / 5 of 9** (8 held-out rows saturate); **×1.1 0.0026 / 9 of 9**; **×1.25 0.0026 / 9 of 9**; ×1.5 0.0038 / 9 of 9; next power of two 0.0044 / 9 of 9 (4 rows clip slightly at 1.0). Same rules at 12 bits: max-abs 0.0122 / 5; ×1.1 0.0053 / 8; ×1.25 0.0062 / 2; ×1.5 0.0075 / 2; next pow2 0.0076 / 4 | score > 0.005 | as above (can-fire 0.0615) | **13 bits survives held-out with any headroom rule** (×1.1 to next power of two: 9 of 9 splits, worst 0.0026–0.0044, margin 1.1–1.9×). Plain max-abs fails at every width because unseen rows clip. 12 bits passes no rule on all splits. **Recommended entry code: 13 bits at 1.25 × the calibrated max-abs** (worst 0.0026, margin 1.9×), or a fixed power-of-two range if no calibration is wanted (0.0044) |
| **P13** logistic head (3484 scores, logits −15.92..3.63) | requant to an 8-bit logit code then a table: max err **0.0096**, mean 0.0015; boundary table on the accumulator (one rounding): max **0.0020** (= half a code, 1/510); 859/3484 codes differ between them | table route max err > 1/256 + 1e-6 | can-fire: a table shifted by one code gives 0.0059 | **requant→table is killed**; the boundary table on the accumulator is the head |
| P13 independent replication (parent session; CLAIMED: script not in repo) | boundary table on the i32 accumulator: max err **0.0020–0.0024** at accumulator scales 2^-8 to 2^-18; requant→σ table: 0.0168 (logit on ±127), 0.0096 (±255) | > 1/256 = 0.003907 | can-fire: accumulator at scale 0.5 fails at 0.061 | **row 13 survives its probe** in the boundary-table form; requant→table killed (as above) |
| P13 follow-up: a true **LUT9** stage | logit as a Codec9 code, odd table tanh(x/2) on the magnitude (`lut9` contract: table[0] = 0, sign kept), output Codec9 at scale 1/255, score = (1 + t)/2 (step 1/510). Max error **0.0084** at the max-abs clip (15.92), **0.0045** at clip 8, **0.0036** (p99 0.0027) at **clip 6** | table route max err > 1/256 (0.0039) | — | **revises the row above**: the killed route was the *unsigned 8-bit σ* table. A LUT9 stage with a tuned logit clip passes, so the head can stay on the existing `lut9` word. The boundary table (0.0020) remains the single-rounding optimum |
| P13 at 9 bits: **boundary table** on the integer accumulator (operator: "measure the boundary table at 9 bits"; scratchpad `probes/p13_boundary9.py`) | acc = round(z/s), thresholds = ⌈logit-boundary/s⌉, code = count of thresholds ≤ acc (compare only, one rounding). Three output codes: **u8** 256 levels (255 thresholds, step 1/255); **u9** 512 levels (511 thresholds, step 1/511); **C9** Codec9 t ∈ −255..255, score = (1 + t/255)/2 (511 levels, step 1/510); tanh(z/2) is odd, so ONE 255-entry table on \|acc\| plus the sign serves all 511 levels. Max error by accumulator scale 2^-8 / 2^-10 / ≥ 2^-12: u8 0.00237 / 0.00202 / **0.00196**; u9 0.00138 / 0.00102 / **0.00098**; C9 0.00142 / 0.00109 / **0.00098**. Mean u8 0.00084, u9 0.00042, C9 0.00042 | max err > half a score step | can-fire: acc scale 0.5 gives 0.061 (all three). Stay-silent: thresholds on the f64 logit give exactly the half step (0.00196 / 0.00098) | **9 bits halves the head's error** (0.0020 → 0.00098, = the half-step optimum) once the accumulator scale is ≤ 2^-12; coarser accumulators add up to 1.4× the half step. **C9 matches u9 at half the table** (255 magnitude thresholds vs 511), and its output is already a Codec9 lane |
| P13 at 9 bits: the **LUT9 stage**, full clip sweep (operator: "measure the logistic head LUT9 stage at 9 bits"; scratchpad `probes/p13_lut9_sweep.py`) | 9 bits in (logit as Codec9, ±255 at clip/255, saturating), 9 bits out (Codec9 t, score step 1/510). Error split into the *input* part (σ of the logit code vs σ(z)) and the *output* part (the table's rounding). Max / mean by clip: 4 → 0.0177 / 0.0070; 5 → 0.0059 / 0.0022; 5.5 → 0.0039 / 0.0015; **6 → 0.0036 / 0.00098** (p99 0.0027); 7 → 0.0044 / 0.00067; 8 → 0.0046; 10 → 0.0054; 15.92 (max-abs) → 0.0084. The output part is ≤ 0.00098 (half step) at every clip; the input part is 0.0029 at the best clip. Below clip 6 the max is the saturation error σ(−clip) (1056 of 3484 logits saturate at clip 6). An 8-bit unsigned LUT (logit code 0..255 over [−clip, clip], u8 σ table) is worse at every clip: best 0.0067 at clip 5.5 | max err > 1/256 (0.0039) | can-fire: a table built for twice the code scale gives 0.153. Stay-silent: no input code, Codec9 output only, gives exactly 0.00098 | **LUT9 passes only at clip 5.5–6.5**, with margin 0.0003 at the best clip. **The input code limits it, not the table:** at 9 bits the error is 3.7× the boundary table's (0.0036 vs 0.00098), and widening the output cannot help. The boundary table on the accumulator stays the head; LUT9 is the fallback when only a Codec9 logit is available |
| **Correction: the LUT9 rows re-measured through the real API** (operator, 2026-12-15: *"lut9 codec9 has compile time NaN API which I think you just violated by hardcoding and the embarrassing fact that you didn't even read"*) | **What was wrong (VERIFIED-IN-CODE):** the LUT9 rows above (P13 LUT9 follow-up, the LUT9 clip sweep, and the ONNX rows that compare against them) came from a hand-rolled Python model that never read `ndarray::hpc::codec9` or `simd::lut9`. (1) **No never-touched sentinel:** Codec9 is u8 magnitude + ONE presence bit, P0M0 = never touched = NaN (`codec9.rs:6-15`); `lut9` keeps P0M0 and turns a touched zero into +0 (`simd_stride.rs:148-210`, `abakus::pm::lift_odd`). The Python `score = (1 + t/255)/2` would have turned a never-touched lane into a fabricated 0.5. (2) **Hardcoded run-time scale:** a lut9 table is valid only under a compile-time `Calibration` (`codec9.rs:23-37`; run-time calibrations exist only behind `lab-calibration`, `codec8.rs:304-308`); the sweeps rebuilt the table per clip at run time and the held-out ONNX probe re-chose the range per split. (3) Rounding was ties-away without naming it (`TiesAway` = TFLite, `TiesEven` = ONNX, `codec8.rs:212-218`). **Re-measured** (scratch crate `lut9probe`, ndarray `f2577a9`, toolchain 1.100.1): one `Calibration` type per clip (SCALE = clip/255, ZERO_POINT 0), `Codec9::<R, C>::encode_touched`, `lut9` with an odd table tanh(z/2) built from `C::SCALE`, `Codec9::<R, Out>::decode` with Out = 1/255. Max / mean, identical for `TiesEven` and `TiesAway`: clip 5.5 **0.00392** / 0.00154 (FAIL); **clip 6 0.00362** / 0.00098 (PASS); 6.5 0.00390 / 0.00101 (PASS); 7 0.00437 (FAIL); 8 0.00455 (FAIL) | max err > 1/256 (0.003906) | sentinel arm: 3 lanes left P0M0 decode to a **NaN score** and the other lanes' error is unchanged; a touched −0.4·SCALE encodes to +0 (codeword 0x100), never the sentinel. Can-fire: codes under clip 6 read through a table built for clip 8 give 0.0665 | **The numbers stand** (same max and mean as the Python sweep at every clip), **but they were not API-conformant until now.** Two statements are corrected: LUT9 passes at **clip 6–6.5 only** (5.5 fails at 0.00392, as its own number already said); and a clip is a compile-time `Calibration` choice made once, so the held-out ONNX "range chosen on the calibration half" is a lab-calibration exercise, not the deployable form; the fixed-range rows are the deployable ones |
| **The boundary table through the DR512 API** (operator: "measure the boundary table through the lut9 API"; scratch crate `lut9probe`, bin `boundary`) | **lut9 itself cannot carry this route:** its input is a u8 magnitude (`simd_stride.rs:170`), and the boundary table reads the wide accumulator. What goes through the API instead: (a) the logit as an exact integer q at a compile-time accumulator `Calibration` (`Codec9::<R, Acc>::encode_touched_checked`; `Quantized9::Wide` for \|q\| > 255, `codec9.rs:140-171`); (b) q accumulated by the real `abakus::pm::PmMac` (steps of ≤ 255 × (+1), polarity routed by the API), asserted equal to q lane for lane; `PmMacSum::lane` is `None` for a never-touched lane (`pm.rs:1220-1225`); (c) the 255 thresholds found by evaluating the output codec itself, `Codec9::<R, Out>::encode_touched(tanh(q·Acc::SCALE/2))`, so the table is a function of the two compile-time calibrations and the rounding type only; (d) the output lane by the odd law (`lift_odd`'s presence rule): polarity from the sign, a zero magnitude is +0, never-touched stays P0M0; (e) `Codec9::<R, Out>::decode` (Out = 1/255, score step 1/510). Max / mean, identical for `TiesEven` and `TiesAway`: acc 2^-8 **0.00142** / 0.00043; 2^-10 **0.00109** / 0.00042; 2^-12 **0.00098** / 0.00042; 2^-16 **0.00098** / 0.00042. Wide (\|q\| > 255) lanes: 3105, 3413, 3468, 3483 of 3484 | max err > 1/256 (0.003906); optimum = half step 0.00098 | sentinel arm: 3 never-touched lanes come out of `PmMac` as `None` and decode to a **NaN score**; the others' max stays 0.00098. A touched −0.4 step encodes to +0 (0x100). Can-fire: accumulator scale 0.5 gives 0.0614 | **The 9-bit boundary-table result stands through the API** (identical to the earlier C9 column at every scale). It reaches the half-step optimum from 2^-12 on, 3.7× better than the lut9 route (0.00362). The price is the wide path: at the useful scales almost every accumulator lane is `Wide`, so this head lives on the exact escape, not in a u8 lane |
| **P19** "LUT9 ~99 % vs LUT8 ~84 %" | two candidates (paragraph below): SM9 vs i8 tanh-table coverage **100.00 % vs 95.19 %** (MEASURED here); TurboVec staged-search id agreement **99.1 % vs 84.4 %** (a different quantity) | not within ±2 pp of 99/84 → claim REJECTED as a codec figure | — | **no codec measurement reproduces 99/84**; the only 99/84 pair is TurboVec search agreement |
| P19 complement (parent session; CLAIMED: scratch run, not in repo; details on EXO-631) | **(1) Full-history search that can fire:** both clones unshallowed (lance-graph 11 121 commits, ndarray 5 319, all refs); an ERE pickaxe plus `--grep` for a LUT8/LUT9/lut_u8/TFLite9/Codec9/i9/u9 term on the same line as a 99 % or 84 % figure, either order. Hits: only this entry's own lines (`2aa32d63b`, `a242e9d08`) and tokenizer.json noise; ndarray 0 hits in diffs and messages. **(2) The registered recompute on the blendshape corpus** (3484 truth codes, `compare::exact_match_rates` definition): lut9 vs lut_u8 exact-match = identity 100 % vs 62.17 %; sqrt 100 % vs 45.55 %; tanh(2x) 100 % vs 48.05 % | 0 hits and not within ±2 pp of 99/84 | **the search can fire**: it found this entry's own lines, so its zero elsewhere is evidence, unlike the earlier known-string check | **P19 as registered is REJECTED as a codec figure.** The direction (9-bit sign-magnitude ≥ 8-bit) holds. Not searched: the turbovec fork's history, other repos, Linear |
| P19 provenance (operator, 2026-12-15: *"It was mostly what you already measured plus the fact that TFLite and Onnx and turbovec9 are complementary superpowers for lookup and LUT9 codec9"*) | the figure was never a single codec precision number: it combines what is measured above (9-bit coverage, TurboVec search agreement) with a framing that TFLite, ONNX and turbovec9 complement each other as lookup front ends for LUT9 / Codec9 | — | — | **Provenance, not validation.** Measured in this entry for that framing: the TFLite side (LUT9 / boundary tables for the logistic head, P13) and the turbovec side (9-bit search agreement, palette256 ADC/SDC). The ONNX side is measured in the next row |
| P13, **ONNX side** (operator: "measure the ONNX side for LUT9 codec9"; scratchpad `probes/p13_onnx.py`, `p13_onnx_extra.py`; onnxruntime 1.32.0 CPU) | the same logistic head (3484 real logits) through ONNX Runtime: **A** `com.microsoft` `QLinearSigmoid` (ORT's 256-entry lookup on the uint8 input code); **B** standard-opset QDQ (Q → DQ → Sigmoid → Q → DQ) with all graph optimisations; **B′** the same with optimisations off (float sigmoid between codes); **C** int8 `QLinearSigmoid`. Output code uint8 at 1/255. Max error / mean: uint8 input over min/max (−15.92..3.63) **0.0112** / 0.0017; uint8 over [−6, 6] **0.0074** / 0.0021; best asymmetric uint8 range found on a grid, [−6, 4]: **0.0063**; int8 max-abs 0.0168; int8 clip 6 0.0075. **A, B and B′ agree exactly** at every setting | max err > 1/256 (0.0039) | can-fire: a wrong output scale gives 0.484. Stay-silent: a float `Sigmoid` in ORT gives 1.0e-7 (f32 rounding). (A first can-fire, input zero point +20, did not move the max because it happened to shift the range toward these mostly negative logits; it is not counted.) | **ONNX's quantized sigmoid fails the head's gate at every input range tried.** Best 0.0063 vs LUT9 0.0036 at clip 6, the u8 boundary table 0.00196 and the Codec9 boundary table 0.00098. The gap is the input code: ONNX spends 8 bits over a two-sided range (step 12/255 at [−6, 6]), Codec9 spends 8 bits of magnitude plus a sign (step 6/255) — the ninth bit. ONNX's lookup itself is exact (A = B = B′): it is the same table, so the complementarity is in the *graph exchange*, not in precision. **Reading for the P19 framing:** TFLite and ONNX carry the same u8 lookup; LUT9 / Codec9 adds the sign bit both lack, and the boundary table removes the input code altogether |
| P13, **ONNX side at a 9-bit input** (operator: "measure the ONNX side at 9 bits input"; scratchpad `probes/p13_onnx9.py`; ORT 1.32.0, opset 21) | ONNX has no 9-bit type, so the code is emulated: `Clip(z, −c, c)` → `QuantizeLinear` int16 at c/255 (codes −255..255, Codec9's range) → DQ → `Sigmoid` → Q → DQ. `QLinearSigmoid` accepts only uint8/int8, so **at 9 bits ORT has no lookup op**: the graph runs a float sigmoid between the codes. Max error, symmetric 9-bit input with a 9-bit output (int16 at 1/510): clip 5.5 0.0039; **clip 6 0.00362** (mean 0.00098); 6.5 0.0039; 7 0.0044; 8 0.0046; 15.92 0.0084. With a u8 output (1/255) no clip passes (best 0.0040 at 5.5). Asymmetric 9-bit input (uint16 0..511), best grid range [−6, 4]: **0.00336** with a 9-bit output, 0.0040 with u8. References: 16-bit input 0.00101; 8-bit input via QDQ 0.0064 | max err > 1/256 (0.0039) | can-fire: clip 2 gives 0.120 | **At a 9-bit input, ONNX reproduces LUT9 exactly** (0.00362 and the same means at every clip as the LUT9 sweep above), and passes only with a 9-bit output and clip 6–6.5. A two-sided asymmetric 9-bit range is marginally better (0.0034). **Both ends need the ninth bit**: a 9-bit input into a u8 output still fails. What ONNX lacks is the operator, not the arithmetic: no 9-bit type and no 9-bit lookup, so the int16 emulation costs a float sigmoid where Codec9 reads one table |
| P13, ONNX side at a 9-bit input, **held-out** (operator: "measure the ONNX side at 9 bits held-out"; scratchpad `probes/p13_onnx9_heldout.py`) | the input range is chosen by grid search on the calibration half of the 67 faces (52 logits each), the error measured on the other half; the same 9 splits as the entry-code probe; 9-bit output. **Symmetric 9-bit:** the chosen clip is 6.0 or 6.5; held-out max 0.00345–**0.00390**, mean ≈ 0.0010; **9 of 9 pass**, worst margin 0.3 % under 1/256 (0.00391). **Asymmetric 9-bit:** chosen [−6, 4] (7 splits), [−8, 4], [−7, 4]; held-out max 0.00315–**0.00372**; **9 of 9 pass**, worst margin 5 %. Fixed ranges, no calibration: symmetric clip 6 0.00362, 6.5 0.00390, 7 0.00437; asymmetric [−6, 4] 0.00336, [−8, 4] 0.00372, [−10, 4] 0.00428. Per-face logits span −15.92..−13.19 at the low end and 1.85..3.63 at the high end | max err > 1/256 (0.0039) | as above (can-fire: clip 2 gives 0.120) | **The ONNX 9-bit path survives held-out on every split**, unlike the entry code: here the clip *cuts the tails on purpose* (σ is flat beyond ±6), so an unseen face clips harmlessly instead of saturating a value that matters. The margin is the weak point: symmetric passes by 0.3 % at worst (clip 6.5); asymmetric [−6, 4] is the robust choice (worst 0.00372 held-out, 0.00336 fixed). Neither reaches the Codec9 boundary table (0.00098), which has no input clip at all |

**P19, where the figure might come from** (operator: "might also be turbovec9"). Searched: ndarray (current tree), the lance-graph `main` history back to 2025-09-29 (11 086 commits, a regex pickaxe for LUT8/LUT9/TFLite9 within 80 characters of 99/98/84/83 %), and the AdaWorldAPI/turbovec fork (current tree).

- The lance-graph pickaxe found only this entry's own commit. Its known-string can-fire check also returned 0, so the pickaxe result is not evidence of absence.
- **Candidate A: TurboVec staged search on MedCPT** (`turbovec/docs/api.md:248`, read). 4-bit: **99.1 %** at k=10 and **84.4 %** at k=100 of queries return exactly the whole-index scan's ids. The CHANGELOG (`:57-74`, read) records **82.6 % → 99.1 %** at k=10 from a fix that pulls the query halfway toward the coordinates' centre (a centring / normalisation step). These are **id-agreement fractions of a search**, not codec precision.
- **Candidate B: ndarray `examples/sm9_presence_probe.rs:324-366`** (read). This is a 3σ coverage gate on a **tanh table**: the fraction of 200 000 inputs whose table error is ≤ 0.010. SM9 (the 9-bit sign-magnitude, LUT9-shaped table) must reach 0.9973; i8 (the LUT8-shaped table) must fall below 0.99. **Run here** (`cargo test --release --example sm9_presence_probe three_sigma -- --nocapture`, ndarray `main` shallow clone): `sm9 1.0000, i8 0.9519, paired z 246.9`.
- **Reading.** The direction holds: the 9-bit sign-magnitude tanh table is more exact than the 8-bit one, here 100 % against 95.2 % coverage at a 0.010 tolerance. But no codec measurement found reproduces "99 % vs 84 %". The only 99/84 pair in the searched space is TurboVec's search-agreement figure (Candidate A), which measures which ids a staged search returns, not table precision. Unless the operator names the source, the figure stays a recollection: **do not cite it**; cite the SM9/i8 coverage instead.

**Row 18 revisited** (operator: "It's totally easy though to use LUT9 codec9 in lance-graph-nsl context").

- Row 18 (Fisher z / LUT distance as a comparison lane) was SKIP only because no op *inside the three face graphs* is a distance. It does have a real in-repo consumer.
- `crates/lance-graph-nsl/src/loss.rs` (read in full) implements NSL's graph regularisation loss: weighted L2, L1, cosine and KL/JS-after-softmax between neighbour embeddings, all accumulated in f64 today.
- That loss is a comparison lane by construction. L1 and L2 on Codec9 codes are the exact sign-magnitude distance law (`dr512-epistemic-pm-invariant.md` §[-a,+b]: same P → |m_x − m_y|, opposite P → m_x + m_y). The dot behind cosine is the existing exact SM9 pair or B scan. A LUT8/LUT9 table can stand in for a precomputed distance.
- **New row 34: Codec9 / LUT9 comparison lane for `lance-graph-nsl`'s graph loss, outside the face graphs.**
  - **Correction:** the probe already exists. `crates/lance-graph-nsl/src/eval.rs` (read in full) carries an SM9 lane mirroring `hpc::codec9` (magnitude u8 + presence, +0 canonical, ties away, ±255), with ignored report-probes against the frozen TF golden cases and seeded sweeps. Row 34 is **ALREADY-HAVE**.
  - **Run here** (operator: "Probe the NSL graph loss on Codec9"): `cargo test --release --manifest-path crates/lance-graph-nsl/Cargo.toml -- --include-ignored --nocapture --test-threads=1`, 36/36 pass. The f32 reference matches TF within 1–3 ULP.

| measurement | Codec9 (SM9) | int8 | note |
|---|---|---|---|
| golden `cos_axis_d32`, rel err | **6.4e-5** | 2.9e-3 | |
| golden L2/L1 d32–d128, rel err | 2e-4 – 2e-3 | 6e-4 – 2.4e-3 | |
| sweep, distinct neighbours (noise ≥ 0.05), median rel err | 4e-4 – 1.4e-2 | 1e-3 – 5.5e-2 | Codec9 ≈ 2–4× better |
| sweep, **near-duplicate** neighbours (noise 0.01 / 0.001), median | **0.26 / 8.9** | 1.0 / 19 | both endpoint codings fail |
| int8 source + int8 **residual** (tgt − src) | — | **2–7e-4 at every noise** | the representation, not the width, is the lever |
| KL/JS on quantised logits, median | 2e-3 – 2e-2 | 4e-3 – 5e-2 | an int8 *output* grid (TFLM o256) is catastrophic; o32768 is harmless |
| gradient cosine p05, L2 noise 0.14 | 0.999 | 0.996 | |
| edge weights, sim ≥ 0.95, top-1 neighbour order changed | SM9 at fixed 1/255: **20.6 %** (14 distinct codes) | Fisher-z i8: 0.6 % | calibrated 9-bit z-range (`zlin_9`) best: 0.3–0.4 % top-1 on the sim ≥ 0.8 arms |

**Reading.**

1. Codec9 beats int8 by about 2–4× on the graph loss wherever neighbours differ.
2. For near-duplicate neighbours, which NSL graphs are full of, quantising both endpoints at any of these widths destroys the residual the loss measures. **Residual coding** fixes it even in int8.
3. **Codec9 at a fixed unit scale is the wrong code for one-signed, bunched edge weights.** This is the same finding as helix8/helix9 above: a zero-centred sign-magnitude code wastes its range there, and a calibrated offset code over the Fisher-z range is the right shape.

**Operator correction** ("Doesn't palette256 focus literally everything on leaf [a,b]? If you do fisherz for any reason other than hemisphere you double the error by cosine roundtrip"). The data already measured agrees. Two restatements follow.

**1. The "calibrated offset code" is palette256's leaf window [a, b], not a new code.** Every recommendation above for a "calibrated 9-bit code over the range" reads as palette256's leaf [a, b] at 9 bits.

**2. Fisher z belongs to the hemisphere (the rim), not to value coding.** Decoding goes code → z → tanh → cosine, and a z bucket is stretched by 1/(1 − c²) away from the rim. Measured, from the NSL probes above:

| measurement | Fisher z | linear on [a, b] |
|---|---|---|
| palette256 pair LUT, max abs error, all pairs | 1.46e-2 / 1.04e-2 | 3.21e-3 / 3.16e-3 (3–4.5× better) |
| same LUT, cos > 0.9 only | 2.2e-3 / 1.9e-3 | 3.2e-3 / 3.2e-3 |
| uniform edge weights, mean abs error | 1.41e-3 (`fisher_z_i8`, which also truncates) | `zlin_8` with rounding: 7.1e-4 |

- Fisher z wins only where the task is ordering values near cosine 1: top-k neighbours, i.e. the rim, which is the hemisphere's own job.
- The "Fisher z earns its place" reading of the cosine stand-in was measured on top-5 neighbours, a rim metric. It does not license Fisher z as a general value codec.
- The `fisher_z_i8` edge-weight error also carries `FamilyGamma`'s truncation; the rounding twin halves it.

**palette256 leaf [a, b] at 8 vs 9 bits** (operator: "measure palette256 leaf [a,b] at 8 vs 9 bit. To my memory it's 0.9972 exact").

**Source of the number.** `0.9973` is the operator's palette256 exactness band, "mean Spearman ρ ≥ 0.9973" (band 0.9973–0.9995), in `crates/lance-graph-planner/examples/probe_adc_cosine_head_to_head.rs:5-6` (read in full). That probe ranks 4 096 candidates by an ADC cosine distance summed over 6 subspace tables × 256 centroids. Each per-query table is an [a, b] code with one shared (min, span).

**Setup.** The probe gained a 512-level (9-bit) arm and an all-arms-vs-exact Spearman. It ran on the real `bge-m3-f16.bgz7` shard (release v0.1.0-bgz-data, SHA-256 `970daa4d…` equals `crates/bgz-tensor/data/manifest.json:114`): 64 queries × 4 096 candidates.

| table code [a, b] | Spearman vs f32 tables (mean / min) | recall@10 vs f32 (mean / min) | Spearman vs exact cosine |
|---|---|---|---|
| 4 bits, 16 levels (falsifier) | **0.9978** (max 0.9989) | — | — |
| 8 bits, 256 | 1.0000 / 0.9999 | 0.9781 / 0.90 | 0.8717 |
| 9 bits, 512 | 1.0000 / 1.0000 | **0.9953** / 0.90 | 0.8719 |
| f32 tables | — | — | 0.8718 |

**Reading (MEASURED).**

1. The remembered 0.9972 matches the **4-bit** regime here: the 16-level falsifier sits at 0.9978. 8 bits already saturates Spearman at 4 dp, so the band passes with wide margin.
2. The ninth bit shows only in the top of the ranking: recall@10 against the f32 tables goes 0.978 → 0.995.
3. Against exact cosine the table width is irrelevant (0.8717 / 0.8719 / 0.8718). The 6×256 codebook error dominates.

**SDC static pair LUT at 8 vs 9 bits** (operator: "measure the 8 vs 9 bit SDC pair LUT too"). In the SDC arm the query is palette-coded too, and the distance is read from static 256×256 pair tables, shipped as u16 (65 536 levels) over each subspace's [a, b]. The probe now keeps the raw f32 pair tables and builds the same tables at 16 / 256 / 512 / 65 536 levels with the same per-plane [a, b]. Same shard, queries and candidates:

| pair-table width | Spearman vs f32 pair-table SDC (mean / min) | recall@10 vs f32 SDC (mean / min) | Spearman vs exact cosine |
|---|---|---|---|
| 4 bits, 16 | **0.997808** / 0.996631 | 0.833 / 0.10 | 0.8461 |
| 8 bits, 256 | 0.999990 / 0.999984 | 0.981 / 0.90 | 0.8492 |
| 9 bits, 512 | 0.999998 / 0.999996 | **0.992** / 0.90 | 0.8494 |
| 16 bits, 65 536 (shipped) | 1.000000 / 1.000000 | 1.000 / 1.00 | 0.8494 |
| f32 pair tables | — | — | 0.8494 |

**Reading (MEASURED).**

1. The 0.9973 band again matches 4 bits (0.9978).
2. Going from 8 to 9 bits moves recall@10 against the f32 tables 0.981 → 0.992. Against exact cosine it moves 0.8492 → 0.8494, which equals f32: on this data the 9-bit pair table is already lossless against the truth.
3. The shipped u16 table is lossless but 768 KB. An 8-bit table is 384 KB; 9 bits packed would be 432 KB, but 768 KB if stored in u16.
4. The SDC-vs-ADC gap comes from coding the query, not from the table width: 0.849 vs 0.872 against exact cosine, whatever the table width.

**9-bit packed pair table** (operator: "measure palette256 leaf [a,b] SDC with 9-bit packed").

**Layout.** Per subspace, a low-byte plane (65 536 B) plus a bit-8 plane of u64 words (8 192 B). 6 × 73 728 B = 432 KB.

**Checks.** The probe asserts that every packed entry decodes equal to the 9-bit u16 table, and that every candidate's SDC sum equals the u16 sum. Both hold. Same shard, two runs:

| pair table | bytes | accuracy | SDC lookup, ns per candidate (run 1 / run 2) |
|---|---|---|---|
| 9-bit packed | **432 KB** | = 9-bit (asserted bit-exact) | 7 / 6 |
| 8-bit u8 | 384 KB | the 8-bit row above | 3 / 3 |
| 9-bit in u16 | 768 KB | the 9-bit row above | 3 / 3 |

**Reading (MEASURED, lab).**

1. Packing is lossless. It keeps the 9-bit accuracy (recall@10 0.992 vs f32 tables; 0.8494 vs exact = f32) at 56 % of the u16 bytes, and costs 48 KB over u8.
2. In this scalar probe loop the bit-plane read doubles the lookup cost (6–7 vs 3 ns per candidate). That is one host and not a SIMD kernel, so it is a lab number.
3. At these sizes every table is cache-resident, so u16 loses nothing on speed here. The byte saving pays only where the tables stop fitting in cache.

The same leaf code measured on single values (scratchpad `probes/p_leaf.py`: face cosines, a palette256 pair LUT, edge weights) gives Pearson ≥ 0.99996 at 8 bits and ≥ 0.99999 at 9 bits. The 9th bit halves the max error exactly.

The probe also prints a pre-existing "ms of table-building" economics line. It is not reported here (no-ms rule) and was left untouched.

**Row 34 verdict:** the comparison lane on Codec9 is sound for the loss in the residual form. For edge weights it needs the calibrated z-range code, not fixed-scale SM9.

**helix8 vs helix9 — lab comparison on the real helix pipeline** (operator: "If you are brutal you can measure helix8 vs helix9"; "We only want lab comparison helix8 vs helix9. Hemisphere is fisher2z").

**Setup.** Lab example `crates/helix/examples/helix8_vs_helix9.rs` (committed). It changes nothing in the crate; helix9 exists only inside the example. The pipeline uses the crate's own public pieces, as in `residue.rs:148-153`:

- hemisphere lift r = √u, with u = (n + ½)/N;
- Fisher-2z, z = arctanh(r);
- Euler hand-off, a = z·STRIDE + γ·(n/N − ln 17);
- quantisation: **helix8** is `RollingFloor` with 256 buckets (the shipped `end_idx`); **helix9** is 512 buckets over the same floor bounds.

**Fidelity gate.** Before any metric, the example asserts that its helix8 index equals `ResidueEncoder::encode(place, n).end_idx` for every residue at every N. It passes.

| N | variant | distinct codes | adjacent residues apart | max err (aligned units) | pair ties | pair flips |
|---|---|---|---|---|---|---|
| 1024 | helix8 (shipped) | 215 | 20.92 % | 0.0266 | 0.840 % | 0.156 % |
| 1024 | helix9 (lab) | 379 | 36.95 % | 0.0133 | 0.426 % | 0.117 % |
| 4096 | helix8 | 245 | 5.96 % | 0.0269 | 0.840 % | 0.144 % |
| 4096 | helix9 | 465 | 11.33 % | 0.0135 | 0.414 % | 0.110 % |
| 65536 | helix8 | 245 | 0.37 % | 0.0269 | 0.852 % | 0.142 % |
| 65536 | helix9 | 489 | 0.74 % | 0.0135 | 0.426 % | 0.106 % |
| all | can-fire: 16 buckets | 16 | ≤ 1.5 % | 0.43 | 12.6 % | 1.24 % |
| all | stay-silent: 2^24 buckets | ≈ N | 99.3 % | 0 | 0 % | **0.072–0.080 %** |

**Reading (MEASURED, lab):**

1. **helix9 halves every quantisation term and nothing more:** distinct codes ×1.9–2.0, max error ÷2, pair ties ÷2.
2. **The flips have a floor no width removes.** The 2^24-bucket arm still flips 0.07–0.08 %. That floor is the floor's designed rim saturation: the encoder's upper bound sits at the 99 % point, so about 0.75 % of residues clamp into the top bucket. The quantisation-attributable flips are about 0.07 pp for helix8 and about 0.03–0.04 pp for helix9, again a halving.
3. **Neither code separates adjacent residues at large N** (0.37 % vs 0.74 % at N = 65 536). Helix's fine resolution lives in the regenerated template, not in the index byte; helix9 does not change that picture.

**Build note.** `cargo clippy` on the helix library fails on pre-existing `approx_constant` lints in `src/constants.rs` (literal `EULER_GAMMA` / `GOLDEN_RATIO`). That predates this work and the example does not touch it.

**Superseded.** The cosine-based "helix8/helix9" tables below are a stand-in built before the real pipeline was in scope. They are kept as the record of what the Fisher-z step does to embedding cosines, not as the helix comparison. Their "widen `end_idx`" consequence is withdrawn (operator: lab comparison only).

**Earlier stand-in, recorded but superseded:**

No artifact by either name exists in the searched space (lance-graph, ndarray, myth and turbovec trees). The comparison was therefore built from what exists:

- **helix8:** `crates/helix` as built. Fisher z = atanh(r), then `RollingFloor`'s 256-bucket unsigned floor quantiser over [lo, hi], decoded at the bucket centre (`quantize.rs`, read in full).
- **helix9:** the same z on a Codec9 sign-magnitude code (±255, round half away, odd, z = 0 exact).
- **Controls:** linear 8/9-bit codes on r itself (no Fisher z), a 4-bit can-fire and an f64 stay-silent.

The data is real cosines from the blendshape model on the myth fixture, in two populations. **Spread:** the 97 tokens of one face after LayerNorm-0, 4656 pairs, r −0.46…1.0. **Bunched:** the 67 faces' class-token embeddings, 2211 pairs, r 0.90…0.99. The script is scratchpad `probes/p_helix.py`.

| top-5 neighbour sets equal (order flips among pairs) | spread | bunched |
|---|---|---|
| helix8, Fisher z + 256-bucket floor (as built) | 94.85 % (1.04 %) | 98.51 % (1.25 %) |
| helix9 as Codec9 sign-magnitude | 94.85 % (0.97 %) | **86.57 %** (2.60 %) |
| 512 floor buckets over the data range [lo, hi] | **96.91 %** (0.51 %) | **100.00 %** (0.63 %) |
| lin8, r on a 256-bucket floor, no z | 45.36 % (1.65 %) | 89.55 % (2.02 %) |
| lin9, r on Codec9 sign-magnitude, no z | 58.76 % (1.11 %) | **13.43 %** (21.6 %) |
| can-fire: 16 buckets | 38.14 % (16.3 %) | 32.84 % (19.4 %) |
| stay-silent: f64 | 100 % (0 %) | 100 % (0 %) |

**Reading (MEASURED, one model, 67 near-identical faces; it shows the shape of the effect, not general recall):**

1. **Fisher z earns its place.** On spread data it doubles top-5 agreement (45 % → 95 %).
2. **Sign-magnitude Codec9 is the wrong code shape for a one-signed comparison value.** On bunched data every z is positive, so a zero-centred ±range wastes about half the codes. helix9 falls below helix8 (86.6 % vs 98.5 %), and lin9 collapses to 13 %.
3. **The ninth bit pays only when it refines the data range.** 512 buckets over [lo, hi] reach 96.9 % and 100 %.

**Width ladder** (operator: "Helix is normally 24 bit; 8 vs 9 bit must be extremely coarse"). Helix's 24 bits are the three bytes of a `ResidueEdge` (`residue.rs:20-27`, read): `start_idx` (place anchor), `end_idx` (the Fisher-z residue) and `floor_version`. The *value* is therefore one byte of z, and the 8-bit row above is today's helix value precision. Widening z gives (scratchpad `probes/p_helix_ladder.py`):

| z width | spread: top-5 / order flips (range-floor · sign-magnitude) | bunched (range-floor · sign-magnitude) |
|---|---|---|
| 8 | 94.85 / 1.04 % · 87.63 / 1.97 % | 98.51 / 1.25 % · 71.64 / 5.26 % |
| 9 | 96.91 / 0.51 % · 94.85 / 0.97 % | 100 / 0.63 % · 86.57 / 2.60 % |
| 10 | 96.91 / 0.25 % · 95.88 / 0.47 % | 100 / 0.31 % · 92.54 / 1.29 % |
| 12 | 98.97 / 0.065 % · 97.94 / 0.12 % | 100 / 0.073 % · 100 / 0.32 % |
| 14 | 100 / 0.016 % · 98.97 / 0.033 % | 100 / 0.015 % · 100 / 0.080 % |
| 16 | 100 / 0.0025 % · 100 / 0.0083 % | 100 / 0.0053 % · 100 / 0.020 % |
| 20 | 100 / 0 · 100 / 0 | 100 / 0.0005 % · 100 / 0.0010 % |
| 24 | 100 / 0 · 100 / 0 | 100 / 0 · 100 / 0 |

What the ladder shows:

- Order flips roughly halve per added bit.
- At 20–24 bits no pair changes order on this data.
- The range-floor code is ahead at every width. On one-signed bunched data the gap is about 2 bits (12-bit range-floor ≈ 14-bit sign-magnitude).
- (A proposal to widen `end_idx` stood here. It is withdrawn: the operator asked for a lab comparison only.)

Consequence for the comparison lane (rows 18 and 34): a 9-bit comparison code should be an *offset* 9-bit code over the calibrated range, not Arithmetic511 sign-magnitude. Sign-magnitude stays right for the signed, zero-centred *compute* lanes (activations, LayerNorm outputs), where P×M arithmetic needs it.

## Not searched

- BRECQ and QAT-for-PTQ literature were not read.
- The model cards were not opened. The Qualcomm W8A8 face-detector card returned 401.
- The MediaPipe calculators (anchors, NMS, metadata branch) were read by the old session only.
- Linear was not searched for the LUT9/LUT8 figure.
- The old session's ablation scripts were not re-run here; they sit in the old container.

## Closeout

`STATUS: open | OUTCOME: purpose census + exploration map; 3 ADOPT-NOW (row 16 promoted after P16 replicated), 2 ADOPT-AFTER-Q1, 11 PROBE, 2 PARK, 3 SKIP; two operators (an offline-multiplier requant epilogue; a run-time correctly rounded a/√b) plus an i32 Exit terminal; wave 2 (splat3d / pillar / jc / blasgraph) adds 12 rows, all f32/f64, changing no verdict and contributing certification and gate statistics; image-free probes: P16 / P7 / P8 / P11 / P12 PASS, P13 kills requant→table in favour of the boundary table, P15 keeps the i32 exit, P14 inconclusive on noise, P11's one-vs-two rounding closed (no code moved), P19 not reproduced (SM9 vs i8 tanh coverage 100 % vs 95.2 %) | OPEN: weight width (operator decision after P5/P20); real face images (P14, P20, and P3/P4/P5 behind them)`
